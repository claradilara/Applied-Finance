################################################################################ 
# Exercises

# Exercise 1.1
# Import quotations for any asset of your choice using either provided files or 
# quantmod package from first labs. Then calculate logarithmic returns on that 
# asset and compare Value-at-Risk estimates for 2021 from historical simulation,
# GARCH models and filtered historical simulation (models should be built on the 
# data prior to 01-01-2021 with moving window method). Does the quality of the 
# models change? Are some approaches much better than the others? What caused 
# such behavior? Plot the VaR estimates together with data.


# ===============================
rm(list = ls())

library(quantmod)
library(zoo)
library(xts)
library(rugarch)
library(ggplot2)

################################################################################

# Download S&P 500 data
getSymbols("^GSPC", from = "2010-01-01", src = "yahoo")

prices  <- Cl(GSPC)
returns <- na.omit(diff(log(prices)))

# Ensure Date index (important!)
index(returns) <- as.Date(index(returns))

# Restrict dataset strictly to 2010–2021
returns <- returns[
  index(returns) >= as.Date("2010-01-01") &
    index(returns) <= as.Date("2021-12-31")
]

# Final sanity check
stopifnot(nrow(returns) > 1000)

################################################################################

train_data <- returns[
  index(returns) < as.Date("2021-01-01")
]

test_data <- returns[
  index(returns) >= as.Date("2021-01-01") &
    index(returns) <= as.Date("2021-12-31")
]

# Sanity check (CRITICAL)
stopifnot(nrow(test_data) > 200)

################################################################################

p_value    <- 0.025
window_len <- 500

################################################################################

rollHS <- rollapplyr(
  train_data,
  window_len,
  function(x) quantile(x, p_value)
)

VaR_HS <- last(lag(rollHS, 1), nrow(test_data))
VaR_HS <- xts(VaR_HS, index(test_data))

################################################################################

spec <- ugarchspec(
  variance.model = list(model = "sGARCH", garchOrder = c(1, 1)),
  mean.model     = list(armaOrder = c(0, 0), include.mean = FALSE),
  distribution.model = "std"
)

VaR_GARCH <- xts(order.by = index(test_data))

for (i in 1:nrow(test_data)) {
  
  window_data <- tail(
    returns[index(returns) < index(test_data)[i]],
    window_len
  )
  
  fit <- ugarchfit(
    spec,
    window_data,
    solver = "hybrid",
    solver.control = list(trace = 0)
  )
  
  sigma_next <- tail(sigma(fit), 1)
  q <- qdist(
    "std",
    p_value,
    shape = coef(fit)["shape"]
  )
  
  VaR_GARCH[i] <- sigma_next * q
}

################################################################################

rollFHS <- rollapplyr(
  train_data,
  window_len,
  function(x) {
    fit <- ugarchfit(
      spec,
      x,
      solver = "hybrid",
      solver.control = list(trace = 0)
    )
    res <- residuals(fit, standardize = TRUE)
    q <- quantile(sample(res, 10000, replace = TRUE), p_value)
    as.numeric(q * tail(sigma(fit), 1))
  }
)

VaR_FHS <- last(lag(rollFHS, 1), nrow(test_data))
VaR_FHS <- xts(VaR_FHS, index(test_data))


################################################################################

plot_df <- data.frame(
  date    = index(test_data),
  Returns = as.numeric(test_data),
  HS      = as.numeric(VaR_HS),
  GARCH   = as.numeric(VaR_GARCH),
  FHS     = as.numeric(VaR_FHS)
)

# Remove rows where all VaRs are missing (safe)
plot_df <- plot_df[
  !(is.na(plot_df$HS) &
      is.na(plot_df$GARCH) &
      is.na(plot_df$FHS)),
]

stopifnot(nrow(plot_df) > 0)

################################################################################

ggplot(plot_df, aes(x = date)) +
  geom_line(aes(y = Returns, colour = "Returns"), alpha = 0.5) +
  geom_line(aes(y = HS, colour = "HS"), linewidth = 0.9) +
  geom_line(aes(y = GARCH, colour = "GARCH"), linewidth = 0.9) +
  geom_line(aes(y = FHS, colour = "FHS"), linewidth = 0.9) +
  labs(
    title = "Value-at-Risk comparison for 2021 (S&P 500)",
    y = "Returns / VaR",
    colour = ""
  ) +
  theme_minimal()


# Exercise 1.2
# Load the data for the credit risk applications. Run necessary preprocessing 
# steps. Train logistic regression, random forest and xgboost models. Compare 
# the models performance for AUC. Are the ML models better or worse than logistic 
# regression? Choose a probability of default threshold level for one of the 
# models and justify your selection.


################################################################################

rm(list = ls())

library(ROCR)
library(randomForest)
library(xgboost)
library(scorecard)

################################################################################

# Load German credit data
data <- read.csv("german_credit.csv", stringsAsFactors = TRUE)

# Basic structure check
str(data)

# Type conversions
data$property <- as.factor(data$property)
data$age <- as.numeric(data$age)
data$credit_amount <- as.numeric(data$credit_amount)

# Example binning (simple & interpretable)
data$credit_amount <- as.factor(
  ifelse(data$credit_amount <= 2500, "0-2500",
         ifelse(data$credit_amount <= 5000, "2501-5000", "5000+"))
)

# Remove missing values
data <- data[complete.cases(data), ]

################################################################################

set.seed(123456)
idx <- sample(1:nrow(data), 0.6 * nrow(data))

train <- data[idx, ]
test  <- data[-idx, ]

################################################################################

model_lr <- glm(default ~ ., data = train, family = binomial)

pred_lr <- predict(model_lr, newdata = test, type = "response")

# AUC
auc_lr <- performance(
  prediction(pred_lr, test$default),
  measure = "auc"
)@y.values[[1]]

auc_lr

################################################################################

model_rf <- randomForest(
  as.factor(default) ~ .,
  data = train,
  ntree = 300
)

pred_rf <- predict(model_rf, newdata = test, type = "prob")[, 2]

# AUC
auc_rf <- performance(
  prediction(pred_rf, test$default),
  measure = "auc"
)@y.values[[1]]

auc_rf

################################################################################

# Convert factors to numeric (required for xgboost)
train_x <- model.matrix(default ~ . - 1, train)
test_x  <- model.matrix(default ~ . - 1, test)

dtrain <- xgb.DMatrix(train_x, label = train$default)
dtest  <- xgb.DMatrix(test_x,  label = test$default)

model_xgb <- xgboost(
  data = dtrain,
  nrounds = 100,
  objective = "binary:logistic",
  eval_metric = "auc",
  verbose = 0
)

pred_xgb <- predict(model_xgb, dtest)

# AUC
auc_xgb <- performance(
  prediction(pred_xgb, test$default),
  measure = "auc"
)@y.values[[1]]

auc_xgb

################################################################################

AUC_results <- data.frame(
  Model = c("Logistic Regression", "Random Forest", "XGBoost"),
  AUC   = c(auc_lr, auc_rf, auc_xgb)
)

AUC_results

################################################################################

# Choose PD threshold = 0.30 (conservative credit policy)
threshold <- 0.30

pred_class <- ifelse(pred_xgb > threshold, 1, 0)

# Confusion matrix
table(
  Actual = test$default,
  Predicted = pred_class
)
