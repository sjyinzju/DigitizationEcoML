library(grf)

args <- commandArgs(trailingOnly = TRUE)
data <- read.csv(args[1], colClasses = c(stock_code = "character"))
jobs <- read.csv(args[2], stringsAsFactors = FALSE)
base <- grep("^pre_", names(data), value = TRUE)
cluster <- as.integer(factor(data$stock_code))
result <- matrix(NA_real_, nrow(data), nrow(jobs))
colnames(result) <- jobs$model
for (fold in sort(unique(data$fold))) {
  cat(sprintf("Q3.5 R regression forests: fold %d\n", fold))
  test <- data$fold == fold
  for (j in seq_len(nrow(jobs))) {
    extra <- strsplit(jobs$additional[j], "[|]")[[1]]
    x <- as.matrix(data[c(base, extra)])
    forest <- regression_forest(
      x[!test, , drop = FALSE], data[[jobs$target[j]]][!test],
      clusters = cluster[!test], num.trees = 300, min.node.size = 20,
      compute.oob.predictions = FALSE, seed = 42, num.threads = 5
    )
    result[test, j] <- predict(forest, x[test, , drop = FALSE])$predictions
  }
}
write.csv(result, args[3], row.names = FALSE)
