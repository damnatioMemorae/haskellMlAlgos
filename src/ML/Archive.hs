module ML.Archive ( extractArchive
                  , findCsv
                  ) where

import qualified Codec.Archive.Zip       as Zip
import qualified Data.ByteString.Lazy    as BL
import qualified Data.Text               as T
import           ML.Types                   (AppError (..), tryIO)
import           Control.Exception          (evaluate)
import           Control.Monad              (forM, forM_, unless)
import           Control.Monad.Trans.Except (ExceptT, throwE)
import           Data.List                  (isPrefixOf, sort)
import           System.FilePath            ( (</>), takeDirectory, takeExtension )
import           System.Directory           ( createDirectoryIfMissing
                                            , doesDirectoryExist
                                            , doesFileExist
                                            , listDirectory
                                            )
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

extractArchive :: FilePath -> FilePath -> ExceptT AppError IO ()
extractArchive zipPath outputDir = do
        bytes   <- tryIO (BL.readFile zipPath)
        archive <- tryIO (evaluate (Zip.toArchive bytes))
        let entries = Zip.zEntries archive
        _       <- tryIO (evaluate (length entries))
        tryIO (createDirectoryIfMissing True outputDir)
        forM_ entries $ \entry -> do
                let rawPath = Zip.eRelativePath entry
                safePath <- case sanitizeEntryPath rawPath of
                        Nothing -> throwE (AppError "archive" ("unsafe archive path: " <> T.pack rawPath))
                        Just p  -> pure p
                let
                        destination = outputDir </> safePath
                        isDirectory = not (null rawPath) && last rawPath == '/'
                if isDirectory
                then tryIO (createDirectoryIfMissing True destination)
                else do
                        tryIO (createDirectoryIfMissing True (takeDirectory destination))
                        tryIO (BL.writeFile destination (Zip.fromEntry entry))

sanitizeEntryPath :: FilePath -> Maybe FilePath
sanitizeEntryPath rawPath =
        let
                normalized = map (\c -> if c == '\\' then '/' else c) rawPath
                parts      = splitOnSlash normalized
                absolute   = "/" `isPrefixOf` normalized || (length normalized >= 2 && normalized !! 1 == ':')
        in if absolute || any (== "..") parts then Nothing else Just normalized

splitOnSlash :: String -> [String]
splitOnSlash [] = [""]
splitOnSlash input =
        let (prefix, rest) = break (== '/') input
        in case rest of
                []     -> [prefix]
                (_:xs) -> prefix : splitOnSlash xs

findCsv :: FilePath -> ExceptT AppError IO FilePath
findCsv root = do
        exists <- tryIO (doesDirectoryExist root)
        unless exists $ throwE (AppError "dataset" ("directory does not exist: " <> T.pack root))
        files  <- collect root
        case sort files of
                []    -> throwE (AppError "dataset" ("no CSV file found in " <> T.pack root))
                (f:_) -> pure f
        where collect directory = do
                entries <- tryIO (listDirectory directory)
                fmap concat $ forM entries $ \entry -> do
                        let path = directory </> entry
                        isDirectory <- tryIO (doesDirectoryExist path)
                        if isDirectory then collect path else do
                                isFile <- tryIO (doesFileExist path)
                                pure [ path | isFile, map toLowerAscii (takeExtension path) == ".csv" ]

toLowerAscii :: Char -> Char
toLowerAscii c | c >= 'A' && c <= 'Z' = toEnum (fromEnum c + 32)
               | otherwise            = c
