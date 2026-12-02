module Main where

import qualified Data.Map.Strict  as M
import qualified Data.Vector      as V
import           ML.Types            (Dataset (..), rowCount)
import           System.Random       (mkStdGen)
import           Test.Tasty          (TestTree, defaultMain, testGroup)
import           Test.Tasty.HUnit    (testCase, (@?=))
import           ML.Csv              (parseDouble)
import           ML.Dataset          (detectFeatureColumns, detectTargetColumn, looksNumeric, splitDataset)
import           ML.Metrics          (accuracy, mse, r2)
import           ML.Models.KMeans    (fitKMeans, kmeansK, predictKMeans)
import           ML.Models.Tree      (buildForest, buildTree, predictForest, predictTree)
import           ML.Preprocess       ( applyTransform
                                     , encodeLabels
                                     , fitLabels
                                     , fitTransform
                                     , ftMeans
                                     , ftStds
                                     , labelValues
                                     , oneHot
                                     )
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

tests :: TestTree
tests = testGroup "ml" [ csvTests
                       , datasetTests
                       , preprocessTests
                       , modelTests
                       , metricTests
                       ]

csvTests :: TestTree
csvTests = testGroup "csv" [ testCase "parse plain decimals"      $ parseDouble " 12.5 "  @?= Just 12.5
                           , testCase "parse comma decimal mark"  $ parseDouble "5,00"    @?= Just 5
                           , testCase "reject non-numeric values" $ parseDouble "unknown" @?= Nothing
                           , testCase "reject non-finite values"  $ parseDouble "NaN"     @?= Nothing
                           ]

sampleDataset :: Dataset
sampleDataset = Dataset { datasetColumns = ["note", "age", "triage"]
                        , datasetRows    = V.fromList [ M.fromList [("note", "a"), ("age", "20"), ("triage", "0")]
                                                      , M.fromList [("note", "b"), ("age", "30"), ("triage", "1")]
                                                      , M.fromList [("note", "c"), ("age", "40"), ("triage", "2")]
                                                      , M.fromList [("note", "d"), ("age", "50"), ("triage", "0")]
                                                      ] }

datasetTests :: TestTree
datasetTests = testGroup "dataset" [ testCase "detect target by keyword"                  $ detectTargetColumn sampleDataset            @?= "triage"
                                   , testCase "numeric detection"                         $ do
                                                looksNumeric sampleDataset "age"  @?= True
                                                looksNumeric sampleDataset "note" @?= False
                                   , testCase "feature detection prefers numeric columns" $ detectFeatureColumns sampleDataset "triage" @?= ["age"]
                                   , testCase "deterministic split keeps every row"       $ do
                                                let (trainSet, testSet)   = splitDataset 0.75 (mkStdGen 42) sampleDataset
                                                rowCount trainSet       @?= 3
                                                rowCount testSet        @?= 1
                                   ]

preprocessTests :: TestTree
preprocessTests = testGroup "preprocess" [ testCase "standardisation parameters" $ do
                                                let     transform   = fitTransform [[Just 1, Just 10], [Just 3, Just 10]]
                                                ftMeans transform @?= [2, 10]
                                                ftStds  transform @?= [1, 0]
                                         , testCase "missing values are imputed and zero variance maps to zero"
                                                $ let               transform = fitTransform [[Just 1, Just 10], [Just 3, Just 10]]
                                                  in applyTransform transform [[Just 3, Just 10], [Nothing, Just 10]] @?= [[1, 0], [0, 0]]
                                        , testCase "labels are sorted and one-hot encoded" $ do
                                                let          encoder                   = fitLabels ["b", "a", "b"]
                                                labelValues  encoder                 @?= ["a", "b"]
                                                encodeLabels encoder ["a", "b", "a"] @?= [0, 1, 0]
                                                oneHot       2 1                     @?= [0, 1]
                                        ]

modelTests :: TestTree
modelTests = testGroup "models" [ testCase "decision tree learns a threshold" $ do
                                        let rows   = [[0], [0.1], [1], [1.1]]
                                            labels = [0, 0, 1, 1]
                                            tree   = buildTree 3 1 [0] rows labels
                                        map (predictTree tree) [[0.05], [1.05]] @?= [0, 1]
                                , testCase "random forest trains and predicts" $ do
                                        let rows        = [[0], [0.1], [1], [1.1], [0.2], [0.9]]
                                            labels      = [0, 0, 1, 1, 0, 1]
                                            forest      = buildForest 3 3 1 (mkStdGen 7) rows labels
                                            predictions = map (predictForest forest) rows
                                        length predictions @?= length rows
                                , testCase "k-means separates two groups" $ do
                                        let rows          = [[0, 0], [0, 0.1], [10, 10], [10, 10.1]]
                                            model         = fitKMeans 2 50 1e-6 (mkStdGen 7) rows
                                            [left, right] = predictKMeans model [[0, 0], [10, 10]]
                                        kmeansK model   @?= 2
                                        (left /= right) @?= True
                                ]

metricTests :: TestTree
metricTests = testGroup "metrics" [ testCase "accuracy"   $ accuracy [0, 1, 1] [0, 1, 0] @?= (2 / 3 :: Double)
                                  , testCase "mse"        $ mse      [1, 2]    [1, 3]    @?= (0.5   :: Double)
                                  , testCase "perfect r2" $ r2       [1, 2, 3] [1, 2, 3] @?= (1     :: Double)
                                  ]

--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
main :: IO ()
main = defaultMain tests
