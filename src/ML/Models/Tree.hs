module ML.Models.Tree ( Tree   (..)
                             , Forest (..)
                             , buildTree
                             , buildForest
                             , predictTree
                             , predictForest
                             ) where

import qualified Data.Map.Strict         as M
import           Control.Monad              (replicateM)
import           Control.Monad.State.Strict (State, evalState, state)
import           Data.Aeson                 (FromJSON, ToJSON)
import           Data.List                  (maximumBy, minimumBy, sort, sortOn)
import           Data.Ord                   (comparing)
import           GHC.Generics               (Generic)
import           System.Random              (StdGen, uniformR)
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

data Tree = Leaf { leafClass   :: Int
                 , leafSamples :: Int
                 } | Branch { branchFeature   :: Int
                            , branchThreshold :: Double
                            , branchLeft      :: Tree
                            , branchRight     :: Tree
                            , branchSamples   :: Int
                            } deriving          (Eq, Show, Generic)
                              deriving anyclass (ToJSON, FromJSON)

newtype Forest = Forest { forestTrees :: [Tree] } deriving          (Eq, Show, Generic)
                                                  deriving anyclass (ToJSON, FromJSON)

data Split = Split { splitFeature   :: Int
                   , splitThreshold :: Double
                   , splitImpurity  :: Double
                   }

buildTree :: Int -> Int -> [Int] -> [[Double]] -> [Int] -> Tree
buildTree maxDepth minSamples features rows labels = grow 0 (zip rows labels) where
        grow depth examples | null examples                = Leaf 0 0
                            | depth >= maxDepth            = leaf examples
                            | length examples < minSamples = leaf examples
                            | allSame (map snd examples)   = leaf examples
                            | otherwise                    = case bestSplit features examples of
                                                Nothing    -> leaf examples
                                                Just split ->
                                                        let (leftExamples, rightExamples) = partitionBy split examples
                                                        in if null leftExamples || null rightExamples
                                                           then leaf examples
                                                           else Branch { branchFeature   = splitFeature split
                                                                       , branchThreshold = splitThreshold split
                                                                       , branchLeft      = grow (depth + 1) leftExamples
                                                                       , branchRight     = grow (depth + 1) rightExamples
                                                                       , branchSamples   = length examples
                                                                       }

        leaf examples = Leaf { leafClass   = majority (map snd examples)
                             , leafSamples = length examples
                             }

buildForest :: Int -> Int -> Int -> StdGen -> [[Double]] -> [Int] -> Forest
buildForest numberOfTrees maxDepth minSamples generator rows labels = Forest (evalState (replicateM trees growOne) generator) where
        trees        = max 1 numberOfTrees
        sampleCount  = length rows
        featureCount = if null rows then 0 else length (head rows)
        subsetSize   = max 1 (floor (sqrt (fromIntegral featureCount)) :: Int)
        growOne      = do
                bootstrapped <- replicateM sampleCount (state (uniformR (0, sampleCount - 1))
                                >>= \index -> pure (rows !! index, labels !! index))
                features     <- pickFeatures subsetSize [0 .. featureCount - 1]
                let (bootRows, bootLabels) = unzip bootstrapped
                pure (buildTree maxDepth minSamples (sort features) bootRows bootLabels)

pickFeatures :: Int -> [Int] -> State StdGen [Int]
pickFeatures 0 _                    = pure []
pickFeatures count pool | null pool = pure []
                        | otherwise = do
                                index <- state (uniformR (0, length pool - 1))
                                rest  <- pickFeatures (count - 1) (take index pool ++ drop (index + 1) pool)
                                pure (pool !! index : rest)

bestSplit :: [Int] -> [([Double], Int)] -> Maybe Split
bestSplit features examples =
        let candidates = [ Split feature threshold impurity | feature <- features
                         , (threshold, impurity) <- candidateThresholds feature examples
                         ]
        in case candidates of
                [] -> Nothing
                _  -> Just (minimumBy (comparing splitImpurity) candidates)

candidateThresholds :: Int -> [([Double], Int)] -> [(Double, Double)]
candidateThresholds feature examples =
        let
                total      = counts (map snd examples)
                totalCount = length examples
                sorted     = sortOn (\(row, label) -> (row !! feature, label)) examples
                go [] _ _  = []
                go ((row, label) : rest) leftCounts leftSize = let
                        leftCounts' = M.insertWith (+) label 1 leftCounts
                        leftSize'   = leftSize + 1
                        value       = row !! feature
                        in case rest of
                                ((nextRow, _) : _) | nextRow !! feature /= value -> let
                                        rightCounts = subtractCounts total leftCounts'
                                        rightSize   = totalCount - leftSize'
                                        impurity    = weightedGini totalCount leftSize' leftCounts' rightSize rightCounts
                                        in (value, impurity) : go rest leftCounts' leftSize'
                                _                                                -> go rest leftCounts' leftSize'
        in go sorted M.empty 0

counts :: [Int] -> M.Map Int Int
counts = M.fromListWith (+) . map (\label -> (label, 1))

subtractCounts :: M.Map Int Int -> M.Map Int Int -> M.Map Int Int
subtractCounts total part = M.mapWithKey (\key value -> value - M.findWithDefault 0 key part) total

gini :: M.Map Int Int -> Double
gini classCounts = case M.elems classCounts of
        []     -> 0
        values -> let total = fromIntegral (sum values)
                  in 1 - sum [(fromIntegral value / total) ^ (2 :: Int) | value <- values]

weightedGini :: Int -> Int -> M.Map Int Int -> Int -> M.Map Int Int -> Double
weightedGini total leftSize leftCounts rightSize rightCounts | total == 0 = 0
                                                             | otherwise  = (fromIntegral leftSize  / fromIntegral total) * gini leftCounts
                                                                          + (fromIntegral rightSize / fromIntegral total) * gini rightCounts

partitionBy :: Split -> [([Double], Int)] -> ([([Double], Int)], [([Double], Int)])
partitionBy split =
        foldr (\example (left, right) ->
                if predicate example
                then (example : left, right)
                else (left, example : right))
                ([], [])
        where predicate (row, _) = row !! splitFeature split <= splitThreshold split

allSame :: Eq a => [a] -> Bool
allSame []       = True
allSame (x : xs) = all (== x) xs

majority :: [Int] -> Int
majority []     = 0
majority labels = fst (maximumBy (comparing snd) (M.toList (M.fromListWith (+) (map (\label -> (label, 1)) labels))))

predictTree :: Tree -> [Double] -> Int
predictTree tree point = case tree of
        Leaf label _                          -> label
        Branch feature threshold left right _ -> if point !! feature <= threshold
                                                 then predictTree left point
                                                 else predictTree right point

predictForest :: Forest -> [Double] -> Int
predictForest (Forest trees) point = majority [ predictTree tree point | tree <- trees ]
