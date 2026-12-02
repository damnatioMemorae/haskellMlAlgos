module ML.Dataset ( detectTargetColumn
                         , detectFeatureColumns
                         , looksNumeric
                         , splitDataset
                         , targetValues
                         , rawFeatureMatrix
                         , columnNames
                         ) where

import qualified Data.Map.Strict    as M
import qualified Data.Text          as T
import qualified Data.Vector        as V
import           ML.Csv                (parseDouble)
import           ML.Types              (Dataset (..))
import           Data.List             (find, sort)
import           Data.Maybe            (isJust, mapMaybe)
import           Data.Text             (Text)
import           System.Random         (StdGen)
import           System.Random.Shuffle (shuffle')
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

columnNames :: Dataset -> [Text]
columnNames = sort . datasetColumns

targetKeywords :: [Text]
targetKeywords = [ "triage", "level", "category", "class", "label", "target"
                 , "priority", "severity", "urgency", "classification"
                 ]

detectTargetColumn :: Dataset -> Text
detectTargetColumn dataset = case find containsKeyword names of
        Just name -> name
        Nothing   -> last names
        where
                names                = columnNames dataset
                containsKeyword name = any (`T.isInfixOf` T.toLower name) targetKeywords

looksNumeric :: Dataset -> Text -> Bool
looksNumeric dataset name =
        let
                values  = take 50 (mapMaybe (M.lookup name) (V.toList (datasetRows dataset)))
                present = filter (not . T.null . T.strip) values
                numeric = length (filter (isJust . parseDouble) present)
        in not (null present) && fromIntegral numeric / fromIntegral (length present) >= (0.8 :: Double)

detectFeatureColumns :: Dataset -> Text -> [Text]
detectFeatureColumns dataset target =
        let
                names    = columnNames dataset
                numeric  = filter (\name -> name /= target && looksNumeric dataset name) names
                fallback = filter (/= target) names
        in if null numeric then fallback else numeric

splitDataset :: Double -> StdGen -> Dataset -> (Dataset, Dataset)
splitDataset ratio generator dataset =
        let
                rows                  = V.toList (datasetRows dataset)
                n                     = length rows
                cut                   = max 1 (min (n - 1) (round (fromIntegral n * ratio)))
                (trainRows, testRows) = splitAt cut (shuffle' rows n generator)
        in ( dataset { datasetRows = V.fromList trainRows }
           , dataset { datasetRows = V.fromList testRows }
           )

targetValues :: Text -> Dataset -> [Text]
targetValues column dataset = [ M.findWithDefault "" column row | row <- V.toList (datasetRows dataset) ]

rawFeatureMatrix :: [Text] -> Dataset -> [[Maybe Double]]
rawFeatureMatrix columns dataset = [[ parseDouble (M.findWithDefault "" column row) | column <- columns ]
                                   | row <- V.toList (datasetRows dataset)
                                   ]
