module ML.App (runApp) where

import qualified Data.Text               as T
import           System.Random              (mkStdGen)
import           Control.Monad              (unless, when)
import           Control.Monad.IO.Class     (liftIO)
import           Control.Monad.Trans.Except (ExceptT, throwE)
import           ML.Archive                 (extractArchive, findCsv)
import           ML.Config                  (Options (..))
import           ML.Csv                     (loadCsv)
import           ML.Dataset                 (detectFeatureColumns, detectTargetColumn, splitDataset)
import           ML.Kaggle                  (downloadDataset, loadEnv, lookupSetting)
import           Data.Maybe                 (fromMaybe)
import           Data.Text                  (Text)
import           System.Directory           (createDirectoryIfMissing, doesDirectoryExist, doesFileExist)
import           System.FilePath            ((</>))
import           ML.Training                ( ModelReport (..)
                                            , prepareData
                                            , runTraining
                                            )
import           ML.Types                   ( AppError (..)
                                            , Dataset  (..)
                                            , rowCount
                                            , tryIO
                                            )
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

kaggleOwner :: Text
kaggleOwner = "ilkeryildiz"

kaggleDataset :: Text
kaggleDataset = "emergency-service-triage-application"

runApp :: Options -> ExceptT AppError IO ()
runApp options = do
        csvPath <- resolveCsvPath options
        liftLog ("[ML] Using CSV: " <> T.pack csvPath)
        dataset <- loadCsv csvPath
        let totalRows = rowCount dataset
        when (totalRows < 2) $ throwE (AppError "dataset" ("need at least two rows to split, found " <> tshow totalRows))
        target <- resolveTarget options dataset
        let features = detectFeatureColumns dataset target
        when (null features) $ throwE (AppError "dataset" "no feature columns found")
        validateRatio (optTestRatio options)
        let
                trainRatio          = 1 - optTestRatio options
                (trainSet, testSet) = splitDataset trainRatio (mkStdGen (optSeed options)) dataset
                prepared            = prepareData trainSet testSet target features
        liftLog ("[ML] Target column: " <> target)
        liftLog ("[ML] Feature columns: " <> T.intercalate ", " features)
        liftLog ("[ML] Algorithm: " <> fromMaybe "all" (optAlgorithm options))
        liftLog ("[ML] Train rows: "
                <> tshow (rowCount trainSet)
                <> ", test rows: "
                <> tshow (rowCount testSet))
        liftLog "[ML] Training model(s)..."
        reports <- runTraining options prepared
        liftLog "[ML] Training complete!"
        printReports reports
        liftLog ("[ML] Model(s) saved to "
                <> T.pack (optModelsDir options)
                <> "/")
        liftLog "[ML] Finished!"

resolveTarget :: Options -> Dataset -> ExceptT AppError IO Text
resolveTarget options dataset = case optTarget options of
        Nothing                                        -> pure (detectTargetColumn dataset)
        Just name | name `elem` datasetColumns dataset -> pure name
                  | otherwise                          -> throwE (AppError "dataset" ("target column not found: " <> name))

validateRatio :: Double -> ExceptT AppError IO ()
validateRatio ratio = unless (ratio >= 0 && ratio < 1)
        $ throwE (AppError "dataset" ("test ratio must be in [0, 1), found " <> tshow ratio))

resolveCsvPath :: Options -> ExceptT AppError IO FilePath
resolveCsvPath options = case optCsv options of
        Just path -> do
                exists <- tryIO (doesFileExist path)
                unless exists $ throwE (AppError "dataset" ("CSV file does not exist: " <> T.pack path))
                pure path
        Nothing   -> do
                let
                        dataDir    = optDataDir options
                        zipPath    = dataDir </> "dataset.zip"
                        extractDir = dataDir </> "dataset"
                tryIO (createDirectoryIfMissing True dataDir)
                zipExists <- tryIO (doesFileExist zipPath)
                dirExists <- tryIO (doesDirectoryExist extractDir)
                when (optRefresh options || not zipExists) $ downloadTo zipPath
                when (optRefresh options || not dirExists) $ do
                        liftLog "[ML] Extracting dataset..."
                        extractArchive zipPath extractDir
                        liftLog "[ML] Extraction complete!"
                findCsv extractDir

downloadTo :: FilePath -> ExceptT AppError IO ()
downloadTo zipPath = do
        env      <- liftIO loadEnv
        username <- liftIO (lookupSetting env "KAGGLE_USERNAME")
        apiKey   <- liftIO (lookupSetting env "KAGGLE_APIKEY")
        liftLog "[ML] Downloading dataset from Kaggle..."
        downloadDataset ((,) <$> username <*> apiKey) (kaggleOwner, kaggleDataset) zipPath
        liftLog "[ML] Download complete!"

printReports :: [ModelReport] -> ExceptT AppError IO ()
printReports reports = do
        liftLog "[ML] Results:"
        mapM_ printReport reports
        where printReport report = liftLog ("  - "
                <> reportName report
                <> ": "
                <> T.intercalate ", " (reportDetails report))

liftLog :: Text -> ExceptT AppError IO ()
liftLog = liftIO . putStrLn . T.unpack

tshow :: Show a => a -> Text
tshow = T.pack . show
