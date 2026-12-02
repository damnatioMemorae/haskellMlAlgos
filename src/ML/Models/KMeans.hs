module ML.Models.KMeans ( KMeansModel (..)
                               , fitKMeans
                               , predictKMeans
                               , inertia
                               ) where

import qualified Synapse.Tensors.Vec   as V
import           Data.Aeson            (FromJSON, ToJSON)
import           Data.Foldable         (toList)
import           Data.List             (minimumBy)
import           Data.Ord              (comparing)
import           GHC.Generics          (Generic)
import           Synapse.Tensors       (Indexable ((!)))
import           System.Random         (StdGen)
import           System.Random.Shuffle (shuffle')
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

data KMeansModel = KMeansModel { kmeansK          :: Int
                               , kmeansCentroids  :: [[Double]]
                               , kmeansInertia    :: Double
                               , kmeansIterations :: Int
                               } deriving (Eq, Show, Generic)
                                 deriving anyclass (ToJSON, FromJSON)

fitKMeans :: Int -> Int -> Double -> StdGen -> [[Double]] -> KMeansModel
fitKMeans requestedK maxIterations tolerance generator rows =
        let
                points                  = map V.fromList rows
                k                       = max 1 (min requestedK (length points))
                initial                 = map V.fromList (take k (shuffle' rows (length rows) generator))
                labels                  = map (`nearestCentroid` centroids) points
                finalInertia            = sum [ squaredDistance point (centroids !! label) | (point, label) <- zip points labels ]
                (centroids, iterations) = converge maxIterations tolerance points initial
        in KMeansModel { kmeansK          = k
                       , kmeansCentroids  = map toList centroids
                       , kmeansInertia    = finalInertia
                       , kmeansIterations = iterations
                       }

converge :: Int -> Double -> [V.Vec Double] -> [V.Vec Double] -> ([V.Vec Double], Int)
converge maxIterations tolerance points = go 1
        where go iteration centroids | iteration > maxIterations = (centroids, maxIterations)
                                     | otherwise =
                                        let
                                                labels        = map (`nearestCentroid` centroids) points
                                                nextCentroids = updateCentroids centroids labels
                                                movement      = sum (zipWith squaredDistance centroids nextCentroids)
                                        in if movement < tolerance
                                           then (nextCentroids, iteration)
                                           else go (iteration + 1) nextCentroids

              updateCentroids centroids labels = [ case [ point | (point, label) <- zip points labels, label == cluster ] of
                                                        []            -> centroid
                                                        clusterPoints -> meanVector clusterPoints
                                                 | (cluster, centroid) <- zip [0 ..] centroids
                                                 ]

nearestCentroid :: V.Vec Double -> [V.Vec Double] -> Int
nearestCentroid point centroids = fst (minimumBy (comparing snd) [ (index, squaredDistance point centroid)
                                                                 | (index, centroid) <- zip [0 ..] centroids
                                                                 ])

squaredDistance :: V.Vec Double -> V.Vec Double -> Double
squaredDistance a b = V.squaredMagnitude (a - b)

meanVector :: [V.Vec Double] -> V.Vec Double
meanVector points = case points of
        []       -> V.empty
        (p : _)  -> let
                        count     = fromIntegral (length points)
                        dimension = V.size p
                    in V.fromList [ sum [ point ! column | point <- points ] / count
                                  | column <- [0 .. dimension - 1]
                                  ]

predictKMeans :: KMeansModel -> [[Double]] -> [Int]
predictKMeans model = map (\row -> nearestCentroid (V.fromList row) (map V.fromList (kmeansCentroids model)))

inertia :: KMeansModel -> [[Double]] -> Double
inertia model rows =
        let centroids = map V.fromList (kmeansCentroids model)
        in sum [ squaredDistance (V.fromList row) (centroids !! label)
               | row <- rows , let label = nearestCentroid (V.fromList row) centroids
               ]
