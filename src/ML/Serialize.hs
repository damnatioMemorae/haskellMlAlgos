module ML.Serialize ( ModelArtifact (..)
                    , saveArtifact
                    , payload
                    ) where

import qualified Data.Aeson.Key          as Key
import qualified Data.ByteString.Lazy    as BL
import           ML.Preprocess              (FeatureTransform)
import           ML.Types                   (AppError, tryIO)
import           Control.Monad.Trans.Except (ExceptT)
import           Data.Aeson                 (FromJSON, ToJSON, Value, encode, object, (.=))
import           Data.Text                  (Text)
import           GHC.Generics               (Generic)
import           System.Directory           (createDirectoryIfMissing)
import           System.FilePath            (takeDirectory)
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

data ModelArtifact = ModelArtifact { artifactKind      :: Text
                                   , artifactFeatures  :: [Text]
                                   , artifactTarget    :: Text
                                   , artifactClasses   :: [Text]
                                   , artifactTransform :: FeatureTransform
                                   , artifactModel     :: Value
                                   } deriving          (Show, Generic)
                                     deriving anyclass (ToJSON, FromJSON)

payload :: [ (Text, Value) ] -> Value
payload fields = object [ Key.fromText key .= value | (key, value) <- fields ]

saveArtifact :: FilePath -> ModelArtifact -> ExceptT AppError IO ()
saveArtifact path artifact = do
        tryIO (createDirectoryIfMissing True (takeDirectory path))
        tryIO (BL.writeFile path (encode artifact))
