module ML.Training ( PreparedData (..)
                          , ModelReport  (..)
                          , prepareData
                          , runTraining
                          ) where

import qualified Data.Text               as T
import qualified Data.Map.Strict         as M
import qualified Synapse.Tensors.Mat     as Mat
import           ML.Config                  (Options (..))
import           ML.Csv                     (parseDouble)
import           ML.Dataset                 (rawFeatureMatrix, targetValues)
import           ML.Metrics                 (accuracy, clusterCounts, mse, r2, rmse)
import           ML.Models.KMeans           ( KMeansModel (..)
                                            , fitKMeans
                                            , inertia
                                            , predictKMeans
                                            )
import           ML.Models.Neural           ( NeuralClassifier (..)
                                            , NeuralConfig     (..)
                                            , classify
                                            , predictRegression
                                            , trainClassifier
                                            , trainRegression
                                            )
import           ML.Models.Tree             (buildForest, buildTree, predictForest, predictTree)
import           ML.Preprocess              ( FeatureTransform
                                            , LabelEncoder (..)
                                            , applyTransform
                                            , encodeLabels
                                            , fitLabels
                                            , fitTransform
                                            , oneHot
                                            )
import           ML.Serialize               (ModelArtifact (..), saveArtifact)
import           ML.Types                   ( Algorithm (..)
                                            , AppError  (..)
                                            , Dataset
                                            , allAlgorithms
                                            , algorithmName
                                            , tryIO
                                            )
import           Control.Monad              (forM, when)
import           Control.Monad.IO.Class     (liftIO)
import           Control.Monad.Trans.Except (ExceptT, throwE)
import           Data.Aeson                 (Value, object, (.=))
import           Data.Foldable              (toList)
import           Data.List                  (intercalate)
import           Data.Maybe                 (fromMaybe, isJust)
import           Data.Text                  (Text)
import           System.FilePath            ((</>))
import           System.Random              (StdGen, mkStdGen, split)
import           Text.Printf                (printf)
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

data PreparedData = PreparedData { preparedFeatureColumns :: [Text]
                                 , preparedTargetColumn   :: Text
                                 , preparedClasses        :: [Text]
                                 , preparedLabelEncoder   :: LabelEncoder
                                 , preparedTransform      :: FeatureTransform
                                 , preparedTrainX         :: [[Double]]
                                 , preparedTestX          :: [[Double]]
                                 , preparedTrainLabels    :: [Int]
                                 , preparedTestLabels     :: [Int]
                                 , preparedTrainY         :: [Double]
                                 , preparedTestY          :: [Double]
                                 }

data ModelReport = ModelReport { reportName    :: Text
                               , reportDetails :: [Text]
                               , reportPath    :: FilePath
                               }

prepareData :: Dataset -> Dataset -> Text -> [Text] -> PreparedData
prepareData trainSet testSet target features =
        let
                trainTargets = targetValues target trainSet
                testTargets  = targetValues target testSet
                allTargets   = trainTargets <> testTargets
                encoder      = fitLabels allTargets
                trainLabels  = encodeLabels encoder trainTargets
                testLabels   = encodeLabels encoder testTargets
                numeric      = all (isJust . parseDouble) allTargets
                trainY       = if numeric
                               then map (fromMaybe 0 . parseDouble) trainTargets
                               else map fromIntegral trainLabels
                testY        = if numeric
                               then map (fromMaybe 0 . parseDouble) testTargets
                               else map fromIntegral testLabels
                trainRaw     = rawFeatureMatrix features trainSet
                testRaw      = rawFeatureMatrix features testSet
                transform    = fitTransform trainRaw
        in PreparedData { preparedFeatureColumns = features
                        , preparedTargetColumn   = target
                        , preparedClasses        = labelValues encoder
                        , preparedLabelEncoder   = encoder
                        , preparedTransform      = transform
                        , preparedTrainX         = applyTransform transform trainRaw
                        , preparedTestX          = applyTransform transform testRaw
                        , preparedTrainLabels    = trainLabels
                        , preparedTestLabels     = testLabels
                        , preparedTrainY         = trainY
                        , preparedTestY          = testY
                        }

runTraining :: Options -> PreparedData -> ExceptT AppError IO [ModelReport]
runTraining options prepared = do
        let
                algorithms = selectedAlgorithms (optAlgorithm options)
                generators = generatorStream (mkStdGen (optSeed options))
        forM (zip algorithms generators) $ \(algorithm, generator) -> do
                liftLog ("[ML] Training " <> algorithmName algorithm <> "...")
                trainOne options prepared algorithm generator

selectedAlgorithms :: Maybe Text -> [Algorithm]
selectedAlgorithms selection = case fmap T.toLower selection of
        Nothing    -> allAlgorithms
        Just "all" -> allAlgorithms
        Just name  -> maybe allAlgorithms pure (lookupAlgorithm name)

lookupAlgorithm :: Text -> Maybe Algorithm
lookupAlgorithm name = case [ algorithm | algorithm <- allAlgorithms, algorithmName algorithm == name ] of
        (algorithm : _) -> Just algorithm
        []              -> Nothing

generatorStream :: StdGen -> [StdGen]
generatorStream generator =
        let (current, next) = split generator
        in current : generatorStream next

trainOne :: Options -> PreparedData -> Algorithm -> StdGen -> ExceptT AppError IO ModelReport
trainOne options prepared algorithm generator = case algorithm of
        KMeans  -> trainKMeans       options prepared generator
        LinReg  -> trainLinear       options prepared generator
        LogReg  -> trainLogistic     options prepared generator
        DecTree -> trainDecisionTree options prepared generator
        RandFor -> trainRandomForest options prepared generator

trainKMeans :: Options -> PreparedData -> StdGen -> ExceptT AppError IO ModelReport
trainKMeans options prepared generator = do
        let
                model            = fitKMeans (optK options) (optMaxIter options) (optTol options)
                        generator (preparedTrainX prepared)
                trainAssignments = predictKMeans model (preparedTrainX prepared)
                testAssignments  = predictKMeans model (preparedTestX prepared)
                testInertia      = inertia model (preparedTestX prepared)
                details          = [ "k="              <> tshow (kmeansK model)
                                   , "iterations="     <> tshow (kmeansIterations model)
                                   , "train inertia="  <> fmt (kmeansInertia model)
                                   , "test inertia="   <> fmt testInertia
                                   , "train clusters=" <> clusterText trainAssignments
                                   , "test clusters="  <> clusterText testAssignments
                                   ]
                modelJson        = object [ "k"              .= kmeansK model
                                          , "centroids"      .= kmeansCentroids model
                                          , "inertia"        .= kmeansInertia model
                                          , "iterations"     .= kmeansIterations model
                                          , "test_inertia"   .= testInertia
                                          , "train_clusters" .= clusterCounts trainAssignments
                                          , "test_clusters"  .= clusterCounts testAssignments
                                          ]

        path <- saveModel options prepared "kmeans" modelJson
        pure (ModelReport "kmeans" details path)

trainLinear :: Options -> PreparedData -> StdGen -> ExceptT AppError IO ModelReport
trainLinear options prepared generator = do
        let
                (targetMean, targetStd) = meanAndStd (preparedTrainY prepared)
                standardize value       = (value - targetMean) / targetStd
                unstandardize value     = value * targetStd + targetMean
                trainingTargets         = map standardize (preparedTrainY prepared)
        (model, weights, bias) <- tryIO
                (trainRegression (neuralConfig options) generator
                        (preparedTrainX prepared) trainingTargets)
        let
                predictions = map unstandardize (predictRegression model (preparedTestX prepared))
                truth       = preparedTestY prepared
                details     = [ "mse="  <> fmt (mse truth predictions)
                              , "rmse=" <> fmt (rmse truth predictions)
                              , "r2="   <> fmt (r2 truth predictions)
                              ]
                modelJson   = object [ "weights"     .= Mat.toLists weights
                                     , "bias"        .= toList (Mat.flatten bias)
                                     , "target_mean" .= targetMean
                                     , "target_std"  .= targetStd
                                     ]

        path <- saveModel options prepared "linreg" modelJson
        pure (ModelReport "linreg" details path)

trainLogistic :: Options -> PreparedData -> StdGen -> ExceptT AppError IO ModelReport
trainLogistic options prepared generator = do
        let classes = length (preparedClasses prepared)
        when (classes < 1) $ throwE (AppError "logreg" ("expected at least one class, found " <> tshow classes))
        let targets = map (oneHot classes) (preparedTrainLabels prepared)
        classifier <- tryIO
                (trainClassifier (neuralConfig options) classes generator
                        (preparedTrainX prepared) targets)
        let
                predictions = classify classifier (preparedTestX prepared)
                details     = [ "accuracy=" <> fmt (accuracy (preparedTestLabels prepared) predictions)
                              , "classes="  <> T.pack (show (preparedClasses prepared))
                              ]
                modelJson   = object [ "weights"   .= classifierWeights classifier
                                     , "bias"      .= classifierBias classifier
                                     , "classes"   .= preparedClasses prepared
                                     , "input_dim" .= classifierInputDim classifier
                                     ]
        path <- saveModel options prepared "logreg" modelJson
        pure (ModelReport "logreg" details path)

trainDecisionTree :: Options -> PreparedData -> StdGen -> ExceptT AppError IO ModelReport
trainDecisionTree options prepared _generator = do
        let
                dimension   = featureDimension prepared
                tree        = buildTree (optMaxDepth options) (optMinSamples options)
                        [0 .. dimension - 1]
                        (preparedTrainX prepared) (preparedTrainLabels prepared)
                predictions = map (predictTree tree) (preparedTestX prepared)
                details     = [ "accuracy="  <> fmt (accuracy (preparedTestLabels prepared) predictions)
                              , "max depth=" <> tshow (optMaxDepth options)
                              ]
                modelJson   = object ["tree" .= tree]
        path <- saveModel options prepared "dectree" modelJson
        pure (ModelReport "dectree" details path)

trainRandomForest :: Options -> PreparedData -> StdGen -> ExceptT AppError IO ModelReport
trainRandomForest options prepared generator = do
        let
                forest      = buildForest (optNTrees options) (optMaxDepth options)
                                (optMinSamples options) generator
                                (preparedTrainX prepared) (preparedTrainLabels prepared)
                predictions = map (predictForest forest) (preparedTestX prepared)
                details     = [ "accuracy=" <> fmt (accuracy (preparedTestLabels prepared) predictions)
                        , "trees="    <> tshow (optNTrees options)
                        ]
                modelJson   = object ["forest" .= forest]
        path <- saveModel options prepared "randfor" modelJson
        pure (ModelReport "randfor" details path)

neuralConfig :: Options -> NeuralConfig
neuralConfig options = NeuralConfig { neuralEpochs       = max 1 (optEpochs options)
                                    , neuralBatchSize    = max 1 (optBatchSize options)
                                    , neuralLearningRate = optLearningRate options
                                    , neuralMomentum     = optMomentum options
                                    }

featureDimension :: PreparedData -> Int
featureDimension prepared = case preparedTrainX prepared of
        (row : _) -> length row
        []        -> 0

saveModel :: Options -> PreparedData -> Text -> Value -> ExceptT AppError IO FilePath
saveModel options prepared kind modelJson = do
        let
                path     = optModelsDir options </> T.unpack kind <> ".json"
                artifact = ModelArtifact { artifactKind      = kind
                                         , artifactFeatures  = preparedFeatureColumns prepared
                                         , artifactTarget    = preparedTargetColumn prepared
                                         , artifactClasses   = preparedClasses prepared
                                         , artifactTransform = preparedTransform prepared
                                         , artifactModel     = modelJson
                                         }
        saveArtifact path artifact
        pure path

clusterText :: [Int] -> Text
clusterText assignments = T.pack (intercalate ", " [ show cluster <> ":" <> show count
                                                   | (cluster, count) <- M.toAscList (clusterCounts assignments)
                                                   ])

meanAndStd :: [Double] -> (Double, Double)
meanAndStd []     = (0, 1)
meanAndStd values =
        let
                std      = sqrt variance
                mean     = sum values / fromIntegral (length values)
                variance = sum [ (value - mean) ^ (2 :: Int) | value <- values ]
                        / fromIntegral (length values)
        in (mean, if std == 0 then 1 else std)

fmt :: Double -> Text
fmt value = T.pack (printf "%.4f" value)

tshow :: Show a => a -> Text
tshow = T.pack . show

liftLog :: Text -> ExceptT AppError IO ()
liftLog = liftIO . putStrLn . T.unpack
