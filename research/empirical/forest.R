library(grf)

data <- read.csv("forest_input.csv", colClasses = c(stock_code = "character"))
X <- as.matrix(data[startsWith(names(data), "feature_")])
cluster <- as.integer(factor(data$stock_code))
Y <- data$response
W <- data$D

forest <- causal_forest(X, Y, W, clusters = cluster, equalize.cluster.weights = FALSE,
                       honesty = TRUE, num.trees = 2000, min.node.size = 15,
                       seed = 42, num.threads = 3)
calibration <- test_calibration(forest, vcov.type = "HC1")
cal <- data.frame(estimate = calibration[, 1], se = calibration[, 2],
                  statistic = calibration[, 3], p_value_one_sided = calibration[, 4],
                  term = rownames(calibration))
pred <- predict(forest)$predictions
variance <- predict(regression_forest(
  X, (W - forest$W.hat)^2, clusters = cluster, num.trees = 500,
  seed = 42, num.threads = 3
))$predictions
weight <- (W - forest$W.hat) / variance
score <- get_scores(forest, debiasing.weights = weight)

# This file is passed back to Python in the same private temporary directory.
write.csv(data.frame(score, prediction = pred, y_hat = forest$Y.hat,
                     d_hat = forest$W.hat, variance, weight),
          "forest_oob.csv", row.names = FALSE)
write.csv(cal, "forest_calibration.csv", row.names = FALSE)
