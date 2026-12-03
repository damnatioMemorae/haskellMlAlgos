{-# LANGUAGE ScopedTypeVariables #-}

module ML.Types ( AppError  (..)
                , Algorithm (..)
                , Dataset   (..)
                , allAlgorithms
                , algorithmName
                , parseAlgorithm
                , rowCount
                , tryIO
                , throwApp
                ) where

import qualified Data.Text               as T
import qualified Data.Vector             as V
import           Control.Exception          (SomeException, try)
import           Control.Monad.Trans.Except (ExceptT (..), throwE)
import           Data.Map.Strict            (Map)
import           Data.Text                  (Text)
import           Data.Vector                (Vector)
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

data AppError = AppError { appErrorContext :: Text
                         , appErrorDetail  :: Text
                         } deriving (Eq, Show)

throwApp :: Text -> Text -> ExceptT AppError IO a
throwApp context detail = throwE (AppError context detail)

tryIO :: forall a. IO a -> ExceptT AppError IO a
tryIO action = ExceptT $ do
        result <- try action :: IO (Either SomeException a)
        pure $ case result of
                Left exception -> Left (AppError "runtime" (T.pack (show exception)))
                Right value    -> Right value

data Algorithm = KMeans | LinReg | LogReg | DecTree | RandFor deriving (Eq, Ord, Show, Enum, Bounded)

allAlgorithms :: [Algorithm]
allAlgorithms = [minBound .. maxBound]

algorithmName :: Algorithm -> Text
algorithmName = \case
        KMeans  -> "kmeans"
        LinReg  -> "linreg"
        LogReg  -> "logreg"
        DecTree -> "dectree"
        RandFor -> "randfor"

parseAlgorithm :: String -> Either String Algorithm
parseAlgorithm raw = case T.toLower (T.pack raw) of
        "kmeans"  -> Right KMeans
        "linreg"  -> Right LinReg
        "logreg"  -> Right LogReg
        "dectree" -> Right DecTree
        "randfor" -> Right RandFor
        other     -> Left $  "unknown algorithm '"
                          <> T.unpack other
                          <> "'; use kmeans, linreg, logreg, dectree, randfor"

data Dataset = Dataset { datasetColumns :: [Text]
                       , datasetRows    :: Vector (Map Text Text)
                       } deriving (Show)

rowCount :: Dataset -> Int
rowCount = V.length . datasetRows
