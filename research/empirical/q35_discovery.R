library(grf)

args <- commandArgs(trailingOnly = TRUE)
data <- read.csv(args[1], colClasses = c(stock_code = "character"))
jobs <- read.csv(args[2])
stage <- args[5]
trees <- as.integer(args[6])
seed <- as.integer(args[7])
cluster <- as.integer(factor(data$stock_code))
folds <- if (stage == "discovery") sort(unique(data$fold[data$fold > 0])) else 0L

split_names <- function(x) strsplit(x, "[|]")[[1]]

sample_folds <- function(keep) {
  lapply(folds, function(fold) {
    list(train = which(keep & data$fold > 0 & data$fold != fold),
         test = which(keep & data$fold == fold))
  })
}

predict_losses <- function(inputs, additions, targets, partitions) {
  x_base <- as.matrix(data[inputs])
  x_full <- as.matrix(data[c(inputs, additions)])
  y <- as.matrix(data[targets])
  base <- full <- matrix(NA_real_, nrow(data), ncol(y))
  for (fold in partitions) {
    train <- fold$train
    test <- fold$test
    center <- colMeans(y[train, , drop = FALSE])
    scale <- apply(y[train, , drop = FALSE], 2, sd)
    scale[scale == 0] <- 1
    fitted_y <- scale(y[train, , drop = FALSE], center = center, scale = scale)
    fit <- function(x) {
      train_x <- x[train, , drop = FALSE]
      test_x <- x[test, , drop = FALSE]
      args <- list(X = train_x, Y = fitted_y, clusters = cluster[train],
                   num.trees = trees, min.node.size = 20, num.threads = 4,
                   compute.oob.predictions = FALSE, seed = seed)
      if (ncol(y) == 1) {
        args$Y <- as.numeric(fitted_y)
      }
      trainer <- if (ncol(y) == 1) regression_forest else multi_regression_forest
      prediction <- matrix(predict(do.call(trainer, args), test_x)$predictions,
                           nrow = length(test), ncol = ncol(y))
      prediction <- sweep(sweep(prediction, 2, scale, "*"), 2, center, "+")
      (y[test, , drop = FALSE] - prediction)^2
    }
    base[test, ] <- fit(x_base)
    full[test, ] <- fit(x_full)
  }
  list(base = base, full = full)
}

gain_interval <- function(losses, test) {
  base <- losses$base[test, , drop = FALSE]
  difference <- base - losses$full[test, , drop = FALSE]
  base_mean <- colMeans(base)
  gain <- colMeans(difference) / base_mean
  influence <- rowMeans(sweep(difference - sweep(base, 2, gain, "*"), 2, base_mean, "/"))
  scores <- rowsum(influence, cluster[test])
  companies <- nrow(scores)
  se <- sqrt(sum(scores^2) * companies / (companies - 1)) / length(test)
  critical <- qt(.975, companies - 1)
  c(gain_pct = 100 * mean(gain), ci_low = 100 * (mean(gain) - critical * se),
    ci_high = 100 * (mean(gain) + critical * se),
    p = 2 * pt(-abs(mean(gain) / se), companies - 1))
}

summary <- details <- list()
for (group in unique(jobs$group)) {
  batch <- jobs[jobs$group == group, ]
  mediators <- split_names(batch$mediators[1])
  first_inputs <- split_names(batch$first_inputs[1])
  first_keep <- complete.cases(data[c(first_inputs, mediators, "D")])
  first <- predict_losses(first_inputs, "D", mediators, sample_folds(first_keep))
  for (j in seq_len(nrow(batch))) {
    cat(sprintf("Q3.5 %s GRF: %s / %s\n", stage, group, batch$domain[j]))
    second_inputs <- split_names(batch$second_inputs[j])
    outcomes <- split_names(batch$outcomes[j])
    keep <- first_keep & complete.cases(data[c(second_inputs, outcomes)])
    partitions <- sample_folds(keep)
    second <- predict_losses(second_inputs, mediators, outcomes, partitions)
    test <- unlist(lapply(partitions, function(fold) fold$test))
    first_stats <- gain_interval(first, test)
    for (y in seq_along(outcomes)) {
      losses <- lapply(second, function(x) x[, y, drop = FALSE])
      second_stats <- gain_interval(losses, test)
      fold_gains <- matrix(NA_real_, length(folds), 2)
      for (k in seq_along(folds)) {
        test_fold <- partitions[[k]]$test
        train_fold <- partitions[[k]]$train
        fold_gains[k, ] <- c(gain_interval(first, test_fold)[1], gain_interval(losses, test_fold)[1])
        details[[length(details) + 1L]] <- data.frame(
          stage = stage, group = group, outcome = outcomes[y], fold = folds[k],
          first_gain_pct = fold_gains[k, 1], second_gain_pct = fold_gains[k, 2],
          n_obs = length(test_fold), n_firms = length(unique(cluster[test_fold])),
          train_firms = length(unique(cluster[train_fold])),
          overlap_firms = length(intersect(cluster[train_fold], cluster[test_fold])))
      }
      names(first_stats) <- paste0("first_", sub("^first_", "", names(first_stats)))
      names(second_stats) <- paste0("second_", names(second_stats))
      summary[[length(summary) + 1L]] <- data.frame(
        stage = stage, group = group, domain = batch$domain[j], outcome = outcomes[y],
        n_obs = length(test), n_firms = length(unique(cluster[test])),
        year_min = min(data$year[test]), year_max = max(data$year[test]),
        first_positive_folds = sum(fold_gains[, 1] > 0),
        second_positive_folds = sum(fold_gains[, 2] > 0),
        as.list(first_stats), as.list(second_stats))
    }
  }
}

write.csv(do.call(rbind, summary), args[3], row.names = FALSE)
write.csv(do.call(rbind, details), args[4], row.names = FALSE)
