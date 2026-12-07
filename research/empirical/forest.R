library(grf)

data <- read.csv("forest_input.csv", colClasses = c(stock_code = "character"))
X <- as.matrix(data[startsWith(names(data), "feature_")])
cluster <- as.integer(factor(data$stock_code))
Y <- data$response
W <- data$D
test <- data$held_out == 1
X_train <- X[!test, , drop = FALSE]
X_test <- X[test, , drop = FALSE]
train_clusters <- cluster[!test]
seed <- as.integer(Sys.getenv("DIGITIZATION_FOREST_SEED", "42"))

y_forest <- regression_forest(X_train, Y[!test], clusters = train_clusters,
                              num.trees = 500, seed = seed, num.threads = 3)
w_forest <- regression_forest(X_train, W[!test], clusters = train_clusters,
                              num.trees = 500, seed = seed + 1L, num.threads = 3)
y_train_hat <- predict(y_forest)$predictions
w_train_hat <- predict(w_forest)$predictions
forest <- causal_forest(X_train, Y[!test], W[!test], Y.hat = y_train_hat, W.hat = w_train_hat,
                       clusters = train_clusters, equalize.cluster.weights = FALSE,
                       honesty = TRUE, num.trees = 2000, min.node.size = 15,
                        seed = seed, num.threads = 3)
calibration <- test_calibration(forest, vcov.type = "HC1")
prediction <- predict(forest, X_test)$predictions
y_hat <- predict(y_forest, X_test)$predictions
d_hat <- predict(w_forest, X_test)$predictions
w_residual <- W[test] - d_hat
y_residual <- Y[test] - y_hat
mean.forest.prediction <- w_residual * mean(prediction)
differential.forest.prediction <- w_residual * (prediction - mean(prediction))
heldout_lm <- lm(y_residual ~ mean.forest.prediction + differential.forest.prediction + 0)
heldout_calibration <- lmtest::coeftest(heldout_lm, vcov = sandwich::vcovCL,
                                       type = "HC1", cluster = cluster[test],
                                       df = length(unique(cluster[test])) - 1)
heldout_calibration[, 4] <- pt(heldout_calibration[, 3],
                              df = length(unique(cluster[test])) - 1, lower.tail = FALSE)
cal_rows <- function(value, sample_name) {
  data.frame(estimate = value[, 1], se = value[, 2], statistic = value[, 3],
             p_value_one_sided = value[, 4], term = rownames(value), sample = sample_name)
}
cal <- rbind(cal_rows(calibration, "training_cluster_oob"),
             cal_rows(heldout_calibration, "heldout_firms"))
variance_forest <- regression_forest(
  X_train, (W[!test] - w_train_hat)^2, clusters = train_clusters,
  num.trees = 500, seed = seed + 2L, num.threads = 3
)
variance <- predict(variance_forest, X_test)$predictions
train_variance_floor <- as.numeric(quantile(predict(variance_forest)$predictions, .01))
weight <- w_residual / variance
score <- prediction + weight * (y_residual - prediction * w_residual)

train_prediction <- predict(forest)$predictions
train_cut <- unname(quantile(train_prediction, c(1/3, 2/3)))
write.csv(data.frame(score, prediction, y_hat, d_hat, variance, weight, train_variance_floor,
                     train_low = train_cut[1], train_high = train_cut[2]),
          "forest_holdout.csv", row.names = FALSE)
write.csv(cal, "forest_calibration.csv", row.names = FALSE)
if (Sys.getenv("DIGITIZATION_FOREST_OOB") == "1") {
  write.csv(data.frame(prediction = train_prediction, d_hat = w_train_hat),
            "forest_oob.csv", row.names = FALSE)
}
