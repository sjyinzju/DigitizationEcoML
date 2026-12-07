library(grf)

args <- commandArgs(trailingOnly = TRUE)
data <- read.csv(args[1], colClasses = c(stock_code = "character"))
doses <- as.numeric(args[3:4])
X <- as.matrix(data[startsWith(names(data), "x_")])
Z <- cbind(data$d, X)
train <- data$held_out == 0
cluster <- as.integer(factor(data$stock_code[train]))

fit <- function(x, y, seed) {
  regression_forest(x[train, , drop = FALSE], y[train], clusters = cluster,
                    num.trees = 400, min.node.size = 20, honesty = TRUE,
                    compute.oob.predictions = FALSE, seed = seed, num.threads = 5)
}
treatment <- fit(X, data$d, 42)
mediator <- fit(Z, data$m, 43)
outcome_features <- cbind(data$d, data$m, X)
outcome <- fit(outcome_features, data$y, 44)
increment <- if (as.integer(args[5]) == 1L) fit(outcome_features, data$y_after, 45) else NULL

evaluation <- which(!train)
training_d <- data$d[train]
training_m <- data$m[train]
near <- sapply(doses, function(d) as.numeric(abs(training_d - d) <= 2.5))
draws <- 48L
grid <- (seq_len(draws) - 0.5) / draws
columns <- c("support_d0", "support_d1", "support_m0", "support_m1", "m0", "m1",
             "y00", "y10", "y11", "all_y00", "all_y10", "all_y11",
             "after_y00", "after_y10", "after_y11")
result <- as.data.frame(matrix(NA_real_, nrow = length(evaluation), ncol = length(columns),
                               dimnames = list(NULL, columns)))
result$index <- data$index[evaluation]
result$observed_m_prediction <- predict(mediator, Z[evaluation, , drop = FALSE])$predictions
result$observed_y_prediction <- predict(outcome, outcome_features[evaluation, , drop = FALSE])$predictions

empirical <- function(weights, row) {
  indices <- seq.int(weights@p[row] + 1L, weights@p[row + 1L])
  value <- training_m[weights@j[indices] + 1L]
  order <- order(value)
  cbind(value = value[order], weight = weights@x[indices][order])
}

inverse_cdf <- function(distribution, probabilities) {
  cumulative <- cumsum(distribution[, "weight"]) / sum(distribution[, "weight"])
  distribution[findInterval(probabilities, cumulative) + 1L, "value"]
}

integrate <- function(forest, d, m, x) {
  features <- cbind(d, as.vector(t(m)), x[rep(seq_len(nrow(x)), each = draws), , drop = FALSE])
  predicted <- predict(forest, features)$predictions
  rowMeans(matrix(predicted, ncol = draws, byrow = TRUE))
}

for (start in seq.int(1L, length(evaluation), by = 200L)) {
  positions <- seq.int(start, min(start + 199L, length(evaluation)))
  idx <- evaluation[positions]
  x <- X[idx, , drop = FALSE]
  dose_support <- as.matrix(get_forest_weights(treatment, x) %*% near)
  result[positions, c("support_d0", "support_d1")] <- dose_support
  eligible <- which(data$coarse[idx] == 1L & rowSums(dose_support >= 0.025) == 2L)
  if (length(eligible) == 0L) next

  x <- x[eligible, , drop = FALSE]
  weight0 <- methods::as(get_forest_weights(mediator, cbind(doses[1], x)), "RsparseMatrix")
  weight1 <- methods::as(get_forest_weights(mediator, cbind(doses[2], x)), "RsparseMatrix")
  m0 <- m1 <- full0 <- full1 <- matrix(NA_real_, nrow(x), draws)
  for (row in seq_len(nrow(x))) {
    dist0 <- empirical(weight0, row)
    dist1 <- empirical(weight1, row)
    limits0 <- inverse_cdf(dist0, c(0.05, 0.95))
    limits1 <- inverse_cdf(dist1, c(0.05, 0.95))
    lower <- max(limits0[1], limits1[1])
    upper <- min(limits0[2], limits1[2])
    overlap0 <- dist0[, "value"] >= lower & dist0[, "value"] <= upper
    overlap1 <- dist1[, "value"] >= lower & dist1[, "value"] <= upper
    support <- c(sum(dist0[overlap0, "weight"]), sum(dist1[overlap1, "weight"]))
    result[positions[eligible[row]], c("support_m0", "support_m1")] <- support
    if (min(support) < 0.5) next
    m0[row, ] <- inverse_cdf(dist0[overlap0, , drop = FALSE], grid)
    m1[row, ] <- inverse_cdf(dist1[overlap1, , drop = FALSE], grid)
    full0[row, ] <- inverse_cdf(dist0, grid)
    full1[row, ] <- inverse_cdf(dist1, grid)
  }

  supported <- which(!is.na(m0[, 1]))
  if (length(supported) == 0L) next
  pos <- positions[eligible[supported]]
  x <- x[supported, , drop = FALSE]
  m0 <- m0[supported, , drop = FALSE]
  m1 <- m1[supported, , drop = FALSE]
  full0 <- full0[supported, , drop = FALSE]
  full1 <- full1[supported, , drop = FALSE]
  result[pos, c("m0", "m1")] <- cbind(rowMeans(m0), rowMeans(m1))
  result[pos, c("y00", "y10", "y11")] <- cbind(
    integrate(outcome, doses[1], m0, x), integrate(outcome, doses[2], m0, x),
    integrate(outcome, doses[2], m1, x)
  )
  result[pos, c("all_y00", "all_y10", "all_y11")] <- cbind(
    integrate(outcome, doses[1], full0, x), integrate(outcome, doses[2], full0, x),
    integrate(outcome, doses[2], full1, x)
  )
  if (!is.null(increment)) {
    result[pos, c("after_y00", "after_y10", "after_y11")] <- cbind(
      integrate(increment, doses[1], m0, x), integrate(increment, doses[2], m0, x),
      integrate(increment, doses[2], m1, x)
    )
  }
}

write.csv(result, args[2], row.names = FALSE)
