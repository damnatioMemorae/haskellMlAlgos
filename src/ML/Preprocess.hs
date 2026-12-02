module ML.Preprocess ( FeatureTransform (..)
                     , LabelEncoder     (..)
                     , fitTransform
                     , applyTransform
                     , fitLabels
                     , encodeLabel
                     , encodeLabels
                     , oneHot
                     ) where

import qualified Data.Map.Strict as M
import           Data.Aeson         (FromJSON, ToJSON)
import           Data.List          (nub, sort, transpose)
import           Data.Maybe         (fromMaybe, mapMaybe)
import           Data.Text          (Text)
import           GHC.Generics       (Generic)
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

data FeatureTransform = FeatureTransform { ftMeans :: [Double]
                                         , ftStds  :: [Double]
                                         } deriving          (Eq, Show, Generic)
                                           deriving anyclass (ToJSON, FromJSON)

fitTransform :: [[Maybe Double]] -> FeatureTransform
fitTransform rows =
        let
                columns = transpose rows
                means   = map columnMean columns
                imputed = [ [ fromMaybe mean value | (value, mean) <- zip row means ] | row <- rows ]
                stds    = map columnStd (transpose imputed)
        in FeatureTransform { ftMeans = means, ftStds = stds }

applyTransform :: FeatureTransform -> [[Maybe Double]] -> [[Double]]
applyTransform transform rows = [[ if std == 0 then 0 else (fromMaybe mean value - mean) / std
                                | (value, mean, std) <- zip3 row (ftMeans transform) (ftStds transform)
                                ]
                                | row <- rows ]

columnMean :: [Maybe Double] -> Double
columnMean values = case mapMaybe id values of
        []       -> 0
        nonEmpty -> sum nonEmpty / fromIntegral (length nonEmpty)

columnStd :: [Double] -> Double
columnStd []     = 0
columnStd values =
        let
                mean     = sum values / fromIntegral (length values)
                variance = sum [(value - mean) ^ (2 :: Int) | value <- values]
        in sqrt (variance / fromIntegral (length values))

newtype LabelEncoder = LabelEncoder { labelValues :: [Text] } deriving          (Eq, Show, Generic)
                                                              deriving anyclass (ToJSON, FromJSON)

fitLabels :: [Text] -> LabelEncoder
fitLabels = LabelEncoder . sort . nub

encodeLabel :: LabelEncoder -> Text -> Maybe Int
encodeLabel encoder label = M.lookup label (labelMap encoder)

encodeLabels :: LabelEncoder -> [Text] -> [Int]
encodeLabels encoder = map (fromMaybe 0 . encodeLabel encoder)

labelMap :: LabelEncoder -> M.Map Text Int
labelMap (LabelEncoder values) = M.fromList (zip values [0 ..])

oneHot :: Int -> Int -> [Double]
oneHot classes index = [ if classIndex == index then 1 else 0 | classIndex <- [0 .. classes - 1] ]
