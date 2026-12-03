module Main (main) where

import qualified Data.Text               as T
import           ML.Types                   (AppError (..))
import           ML.App                     (runApp)
import           ML.Config                  (optionsParser)
import           Control.Monad.Trans.Except (runExceptT)
import           Options.Applicative        (execParser)
import           System.Exit                (exitFailure)
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

main :: IO ()
main = do
        options <- execParser optionsParser
        result  <- runExceptT (runApp options)
        case result of
                Left err -> do
                        putStrLn ("[ML] error ("
                                <> T.unpack (appErrorContext err)
                                <> "): "
                                <> T.unpack (appErrorDetail err))
                        exitFailure
                Right () -> pure ()
