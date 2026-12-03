module ML.Config ( Options (..)
                 , optionsParser
                 ) where

import qualified Data.Text        as T
import           ML.Types            (algorithmName, parseAlgorithm)
import           Data.Text           (Text)
import           Options.Applicative
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

data Options = Options { optAlgorithm    :: Maybe Text
                       , optTarget       :: Maybe Text
                       , optCsv          :: Maybe FilePath
                       , optDataDir      :: FilePath
                       , optModelsDir    :: FilePath
                       , optRefresh      :: Bool
                       , optSeed         :: Int
                       , optTestRatio    :: Double
                       , optEpochs       :: Int
                       , optBatchSize    :: Int
                       , optLearningRate :: Double
                       , optMomentum     :: Double
                       , optK            :: Int
                       , optMaxIter      :: Int
                       , optTol          :: Double
                       , optMaxDepth     :: Int
                       , optMinSamples   :: Int
                       , optNTrees       :: Int
                       } deriving (Show)

optionsParser :: ParserInfo Options
optionsParser = info (helper <*> parser)
        $ mconcat [ fullDesc
                  , progDesc "Train triage models on the Kaggle emergency-service dataset"
                  , header "ML — declarative Haskell ML pipeline (Synapse)"
                  ]

parser :: Parser Options
parser = Options
        <$> optional (argument (eitherReader parseAlgorithmText) (metavar "ALGORITHM"
                                              <> help "kmeans, linreg, logreg, dectree, randfor, or all (default: all)"))
        <*> optional (argument (eitherReader (Right . T.pack)) (metavar "TARGET"
                                              <> help "target column (auto-detected by default)"))
        <*> optional (strOption (long "csv"   <> metavar "PATH"  <> help "use an existing CSV and skip Kaggle download"))
        <*> strOption (long "data-dir"        <> metavar "DIR"   <> value "./data"  <> showDefault <> help "dataset directory")
        <*> strOption (long "models-dir"      <> metavar "DIR"   <> value "./model" <> showDefault <> help "model output directory")
        <*> switch (long "refresh"            <> help "force a fresh Kaggle download and extraction")
        <*> option auto (long "seed"          <> metavar "INT"   <> value 42        <> showDefault <> help "random seed")
        <*> option auto (long "test-ratio"    <> metavar "RATIO" <> value 0.2       <> showDefault <> help "test fraction")
        <*> option auto (long "epochs"        <> metavar "INT"   <> value 800       <> showDefault <> help "neural-network epochs")
        <*> option auto (long "batch-size"    <> metavar "INT"   <> value 32        <> showDefault <> help "neural-network batch size")
        <*> option auto (long "learning-rate" <> metavar "RATE"  <> value 0.01      <> showDefault <> help "neural-network learning rate")
        <*> option auto (long "momentum"      <> metavar "RATE"  <> value 0.9       <> showDefault <> help "SGD momentum")
        <*> option auto (long "k"             <> metavar "INT"   <> value 3         <> showDefault <> help "k-means cluster count")
        <*> option auto (long "max-iter"      <> metavar "INT"   <> value 100       <> showDefault <> help "k-means maximum iterations")
        <*> option auto (long "tol"           <> metavar "EPS"   <> value 1e-4      <> showDefault <> help "k-means convergence tolerance")
        <*> option auto (long "max-depth"     <> metavar "INT"   <> value 10        <> showDefault <> help "tree maximum depth")
        <*> option auto (long "min-samples"   <> metavar "INT"   <> value 5         <> showDefault <> help "tree minimum samples")
        <*> option auto (long "n-trees"       <> metavar "INT"   <> value 10        <> showDefault <> help "random-forest tree count")

parseAlgorithmText :: String -> Either String Text
parseAlgorithmText raw | T.toLower (T.pack raw) == "all" = Right "all"
                       | otherwise                       = algorithmName <$> parseAlgorithm raw
