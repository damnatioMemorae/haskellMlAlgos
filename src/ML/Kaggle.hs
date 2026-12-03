module ML.Kaggle ( downloadDataset
                 , loadEnv
                 , lookupSetting
                 ) where

import qualified Data.ByteString.Base64  as Base64
import qualified Data.ByteString.Lazy    as BL
import qualified Data.Map.Strict         as M
import qualified Data.Text               as T
import qualified Data.Text.Encoding      as TE
import qualified Data.Text.IO            as TIO
import           ML.Types                   (AppError (..), tryIO)
import           Control.Monad              (unless)
import           Control.Monad.Trans.Except (ExceptT, throwE)
import           Data.Maybe                 (mapMaybe)
import           Data.Text                  (Text)
import           Network.HTTP.Client.TLS    (newTlsManager)
import           Network.HTTP.Types.Status  (statusCode)
import           System.Directory           (doesFileExist)
import           System.Environment         (lookupEnv)
import           Network.HTTP.Client
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

loadEnv :: IO (M.Map Text Text)
loadEnv = do
        exists     <- doesFileExist ".env"
        fileValues <- if exists
                      then parseEnv <$> TIO.readFile ".env"
                      else pure M.empty
        pure fileValues

parseEnv :: Text -> M.Map Text Text
parseEnv = M.fromList . mapMaybe mapMaybeLine . T.lines where
        mapMaybeLine line =
                let stripped = T.strip line
                in if T.null stripped || T.isPrefixOf "#" stripped then Nothing
                   else let (key, rest) = T.breakOn "=" stripped
                        in if T.null rest then Nothing
                           else Just (T.strip key, unquote (T.strip (T.drop 1 rest)))

        unquote value | T.length value >= 2
                        , let first    = T.head value
                        , let lastChar = T.last value
                        , (first == '"' && lastChar == '"') || (first == '\'' && lastChar == '\'')
                        = T.init (T.tail value)
                      | otherwise = value

lookupSetting :: M.Map Text Text -> Text -> IO (Maybe Text)
lookupSetting fileValues key = do
        processValue <- lookupEnv (T.unpack key)
        pure $ case processValue of
                Just value -> Just (T.pack value)
                Nothing    -> M.lookup key fileValues

downloadDataset :: Maybe (Text, Text) -> (Text, Text) -> FilePath -> ExceptT AppError IO ()
downloadDataset credentials ownerDataset output = do
        (username, apiKey) <- case credentials of
                Just pair -> pure pair
                Nothing   -> throwE (AppError "kaggle" "missing KAGGLE_USERNAME or KAGGLE_APIKEY; put them in .env or the environment")
        let
                (owner, dataset) = ownerDataset
                url = "https://www.kaggle.com/api/v1/datasets/download/"
                        <> T.unpack owner <> "/" <> T.unpack dataset
                authorization = "Basic " <> Base64.encode (TE.encodeUtf8 (username <> ":" <> apiKey))
        manager  <- newTlsManager
        request  <- parseRequest url
        response <- tryIO $ httpLbs (request { requestHeaders = [("Authorization", authorization)] }) manager
        let code = statusCode (responseStatus response)
        unless (code == 200) $ throwE (AppError "kaggle" ("download failed with HTTP " <> T.pack (show code)))
        tryIO (BL.writeFile output (responseBody response))
