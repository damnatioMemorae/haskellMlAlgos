module ML.Csv ( loadCsv
              , parseDouble
              ) where

import qualified Data.Text               as T
import qualified Data.ByteString         as BS
import qualified Data.ByteString.Lazy    as BL
import qualified Data.Csv                as Csv
import qualified Data.HashMap.Strict     as HM
import qualified Data.Map.Strict         as M
import qualified Data.Vector             as V
import           ML.Types                   (AppError (..), Dataset (..), tryIO)
import           Control.Monad.Trans.Except (ExceptT, throwE)
import           Data.Text                  (Text)
import           Data.Text.Encoding         (decodeLatin1)
import           Text.Read                  (readMaybe)
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

loadCsv :: FilePath -> ExceptT AppError IO Dataset
loadCsv path = do
        bytes <- tryIO (BS.readFile path)
        let options = Csv.defaultDecodeOptions { Csv.decDelimiter = fromIntegral (fromEnum ';') }
        case Csv.decodeByNameWith options (BL.fromStrict bytes) of
                Left err                -> throwE (AppError ("could not parse CSV " <> T.pack path) (T.pack err))
                Right (header, records) -> do
                        let
                                columns = map (T.strip . decodeLatin1) (V.toList header)
                                rows    = V.map rowFromRecord records
                        pure Dataset { datasetColumns = columns, datasetRows = rows }

rowFromRecord :: Csv.NamedRecord -> M.Map Text Text
rowFromRecord record = M.fromList [ (T.strip (decodeLatin1 key), T.strip (decodeLatin1 value))
                                  | (key, value) <- HM.toList record
                                  ]

parseDouble :: Text -> Maybe Double
parseDouble raw = case readMaybe (T.unpack (T.replace "," "." (T.strip raw))) of
        Just value | not (isNaN value || isInfinite value) -> Just value
        _                                                  -> Nothing
