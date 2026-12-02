module ML.Models.Neural ( NeuralConfig     (..)
                               , NeuralClassifier (..)
                               , trainRegression
                               , predictRegression
                               , trainClassifier
                               , predictProbabilities
                               , classify
                               , softmaxValue
                               ) where

import qualified Synapse.Tensors.Mat as M
import qualified Synapse.Tensors.Vec as V
import           Data.Foldable       (toList)
import           Data.List           (maximumBy)
import           Data.Ord            (comparing)
import           Synapse.Autograd
import           Synapse.NN.Batching
import           Synapse.NN.Layers
import           Synapse.NN.LearningRates
import           Synapse.NN.Losses
import           Synapse.NN.Metrics
import           Synapse.NN.Models
import           Synapse.NN.Optimizers
import           Synapse.NN.Training
import           Synapse.Tensors
import           System.Random (StdGen)
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

data NeuralConfig     = NeuralConfig     { neuralEpochs        :: Int
                                         , neuralBatchSize     :: Int
                                         , neuralLearningRate  :: Double
                                         , neuralMomentum      :: Double
                                         } deriving (Eq, Show)

data NeuralClassifier = NeuralClassifier { classifierModel     :: SequentialModel Double
                                         , classifierInputDim  :: Int
                                         , classifierClasses   :: Int
                                         , classifierWeights   :: [[Double]]
                                         , classifierBias      :: [Double]
                                         } deriving (Show)

softmaxValue :: M.Mat Double -> M.Mat Double
softmaxValue matrix =
        let (rows, columns) = M.size matrix
        in  M.generate (rows, columns) $ \(rowIndex, columnIndex) ->
                let
                        row         = M.indexRow matrix rowIndex
                        rowMax      = maximum    (toList row)
                        denominator = sum        [ exp (row ! j - rowMax) | j <- [0 .. columns - 1] ]
                in exp (row ! columnIndex - rowMax) / denominator

softmaxBackward :: SymbolMat Double -> SymbolMat Double -> SymbolMat Double
softmaxBackward softmaxSymbol path =
        let
                columns    = M.nCols (unSymbol softmaxSymbol)
                onesColumn = constSymbol (M.replicate (columns, 1) 1)
                weighted   = path * softmaxSymbol
                rowSums    = weighted `matMul` onesColumn
                broadcast  = transpose (onesColumn `matMul` transpose rowSums)
        in softmaxSymbol * (path - broadcast)

softmax :: SymbolMat Double -> SymbolMat Double
softmax logits =
        let value = softmaxValue (unSymbol logits)
        in symbolicUnaryOp softmaxValue logits [(logits, \path -> softmaxBackward (constSymbol value) path)]

categoricalCrossEntropy :: Loss Double
categoricalCrossEntropy = Loss $ \truth predicted ->
        let
                epsilon = 1e-7
                clipped = elementsMax predicted epsilon
        in negate (mean (truth * log clipped))

accuracyMetric :: Metric Double
accuracyMetric = Metric $ \truth predicted ->
        let
                truthRows     = M.toLists truth
                predictedRows = M.toLists predicted
                total         = length truthRows
                correct       = length [() | (actual, guess) <- zip truthRows predictedRows
                                        , argmax actual == argmax guess
                                        ]
        in M.singleton (if total == 0 then 0 else fromIntegral correct / fromIntegral total)

argmax :: [Double] -> Int
argmax []     = 0
argmax values = fst (maximumBy (comparing snd) (zip [0 ..] values))

trainRegression :: NeuralConfig -> StdGen -> [[Double]] -> [Double] -> IO (SequentialModel Double, M.Mat Double, M.Mat Double)
trainRegression config generator rows targets =
        let dimension       = length (head rows)
            model           = buildSequentialModel (InputSize dimension) [ Layer . layerDense 1 ] :: SequentialModel Double
            dataset         = Dataset (V.fromList [ Sample (V.fromList row) (V.singleton target)
                                                  | (row, target) <- zip rows targets
                                                  ])
            hyperparameters = Hyperparameters { hyperparametersEpochs       = neuralEpochs config
                                              , hyperparametersBatchSize    = neuralBatchSize config
                                              , hyperparametersDataset      = dataset
                                              , hyperparametersLearningRate = LearningRate (const (neuralLearningRate config))
                                              , hyperparametersLoss         = Loss mse
                                              , hyperparametersMetrics      = V.empty
                                              }
        in do
                (trained, _, _, _) <- train model
                        (SGD (neuralMomentum config) False)
                        hyperparameters
                        emptyCallbacks
                        generator
                case getParameters (SymbolIdentifier "neural") trained of
                        [weights, bias] -> pure (trained, unSymbol weights, unSymbol bias)
                        _               -> error "unexpected number of regression parameters"

predictRegression :: SequentialModel Double -> [[Double]] -> [Double]
predictRegression model rows =
        let
                dimension  = length (head rows)
                input      = M.fromLists (length rows, dimension) rows
                output     = M.toLists (forward input model)
        in map head output

trainClassifier :: NeuralConfig -> Int -> StdGen -> [[Double]] -> [[Double]] -> IO NeuralClassifier
trainClassifier config classes generator rows oneHotTargets =
        let
                inputDim        = max (length (head rows)) classes
                paddedRows      = padRows inputDim rows
                model           = buildSequentialModel (InputSize inputDim) [ Layer . layerDense classes
                                                                            , Layer . layerActivation (Activation softmax)
                                                                            ] :: SequentialModel Double
                dataset         = Dataset (V.fromList [ Sample (V.fromList row) (V.fromList target)
                                                      | (row, target) <- zip paddedRows oneHotTargets
                                                      ])
                hyperparameters = Hyperparameters
                                { hyperparametersEpochs       = neuralEpochs config
                                , hyperparametersBatchSize    = neuralBatchSize config
                                , hyperparametersDataset      = dataset
                                , hyperparametersLearningRate = LearningRate (const (neuralLearningRate config))
                                , hyperparametersLoss         = categoricalCrossEntropy
                                , hyperparametersMetrics      = V.singleton accuracyMetric
                                }
        in do
                (trained, _, _, _) <- train model
                        (SGD (neuralMomentum config) False)
                        hyperparameters
                        emptyCallbacks
                        generator
                case getParameters (SymbolIdentifier "neural") trained of
                        [weights, bias] -> pure NeuralClassifier { classifierModel    = trained
                                                                 , classifierInputDim = inputDim
                                                                 , classifierClasses  = classes
                                                                 , classifierWeights  = M.toLists (unSymbol weights)
                                                                 , classifierBias     = toList (M.flatten (unSymbol bias))
                                                                 }
                        _ -> error "unexpected number of classifier parameters"

predictProbabilities :: NeuralClassifier -> [[Double]] -> [[Double]]
predictProbabilities classifier rows =
        let
                padded = padRows     (classifierInputDim classifier) rows
                input  = M.fromLists (length padded, classifierInputDim classifier) padded
        in M.toLists (forward input (classifierModel classifier))

classify :: NeuralClassifier -> [[Double]] -> [Int]
classify classifier = map argmax . predictProbabilities classifier

padRows :: Int -> [[Double]] -> [[Double]]
padRows width rows = [ row ++ replicate (width - length row) 0 | row <- rows ]
