module ML.Metrics ( accuracy
                  , mse
                  , rmse
                  , r2
                  , clusterCounts
                  ) where

import qualified Data.Map.Strict as M
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

accuracy :: [Int] -> [Int] -> Double
accuracy truth predicted | null truth = 0
                         | otherwise  = fromIntegral correct / fromIntegral (length truth)
                        where correct = length [() | (actual, guess) <- zip truth predicted, actual == guess]

mse :: [Double] -> [Double] -> Double
mse truth predicted | null truth = 0
                    | otherwise  = sum (zipWith squaredError truth predicted) / fromIntegral (length truth)
                where squaredError actual guess = (actual - guess) ^ (2 :: Int)

rmse :: [Double] -> [Double] -> Double
rmse truth = sqrt . mse truth

r2 :: [Double] -> [Double] -> Double
r2 truth predicted | null truth = 0
                   | total == 0 = 1
                   | otherwise  = 1 - residual / total
                where
                        mean     = sum truth / fromIntegral (length truth)
                        residual = sum [(actual - guess) ^ (2 :: Int) | (actual, guess) <- zip truth predicted]
                        total    = sum [(actual - mean) ^ (2 :: Int) | actual <- truth]

clusterCounts :: [Int] -> M.Map Int Int
clusterCounts = M.fromListWith (+) . map (\label -> (label, 1))
