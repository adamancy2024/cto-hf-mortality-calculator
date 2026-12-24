# ==============================================================================
# CTO-HF Post-Angiographic In-Hospital Mortality Calculator (v2.0 - Research Use)
# Synchronized Closed-Form 5-Variable L2-Penalized Logistic Regression Model
# ==============================================================================
library(shiny)
library(ggplot2)

SCALER_MEAN <- c(2.8038095238, 3234.5066666667, 95.2850095238, 0.5933333333, 135.4942857143)
SCALER_SD   <- c(0.9348209719, 3479.1824360457, 85.8093004897, 0.4912116539, 20.9986499728)
BETA_STD    <- c(0.8139642746, 0.2225730340, 0.2373910269, -0.7332430766, -0.5691115249)
INTERCEPT_STD <- -3.2477057903

# Fixed Full-Cohort Center 2 Local Model Updating Parameters (Logistic Recalibration)
LOCAL_CAL_A <- -1.6170414468
LOCAL_CAL_B <- 0.4595328256

inv_logit <- function(z) 1 / (1 + exp(-z))

compute_prediction <- function(nyha, bnp, crea, revasc, hb, mode = "raw") {
  x <- c(nyha, bnp, crea, revasc, hb)
  z <- (x - SCALER_MEAN) / SCALER_SD
  phi_raw <- BETA_STD * z
  lp_raw <- INTERCEPT_STD + sum(phi_raw)
  p_raw <- inv_logit(lp_raw)
  phi_upd <- phi_raw * LOCAL_CAL_B
  base_upd <- LOCAL_CAL_A + LOCAL_CAL_B * INTERCEPT_STD
  lp_upd <- base_upd + sum(phi_upd)
  p_upd <- inv_logit(lp_upd)
  feat_names <- c("NYHA Functional Class", "NT-proBNP (pg/mL)", "Creatinine (umol/L)", "Vascular Recanalization", "Hemoglobin (g/L)")
  list(
    lp_raw = lp_raw, p_raw = p_raw, lp_upd = lp_upd, p_upd = p_upd,
    p_active = if (mode == "updated") p_upd else p_raw,
    base_active = if (mode == "updated") base_upd else INTERCEPT_STD,
    phi_active = setNames(if (mode == "updated") phi_upd else phi_raw, feat_names)
  )
}

ui <- fluidPage(
  titlePanel("CTO-HF Post-Angiographic In-Hospital Mortality Calculator (v2.0 - Research Use Only)"),
  sidebarLayout(
    sidebarPanel(
      tags$p(tags$strong("Model:"), " 5-Variable L2-Penalized Logistic Regression (closed-form equation synchronized with manuscript)."),
      selectInput("nyha", "NYHA Functional Class:", choices = c("Class I" = 1, "Class II" = 2, "Class III" = 3, "Class IV" = 4), selected = 4),
      numericInput("bnp", "NT-proBNP (pg/mL):", value = 6500, min = 0, max = 50000, step = 100),
      numericInput("crea", "Serum Creatinine (umol/L):", value = 145, min = 20, max = 1200, step = 5),
      radioButtons("revasc", "Post-Angiographic Vascular Recanalization:", choices = c("No (0)" = 0, "Yes (1)" = 1), selected = 0, inline = TRUE),
      numericInput("hb", "Hemoglobin (g/L):", value = 102, min = 40, max = 220, step = 1),
      hr(),
      radioButtons("cal_mode", "Calibration Mode:",
                   choices = c("Center 1 Development (Raw)" = "raw",
                               "Center 2 Local Updating (Logistic Recalibrated)" = "updated"),
                   selected = "raw"),
      actionButton("preset_low", "Load Low-Risk Example", class = "btn-sm btn-default"),
      actionButton("preset_high", "Load High-Risk Example", class = "btn-sm btn-warning")
    ),
    mainPanel(
      h4("Predicted In-Hospital Mortality Risk (Research Use Only)"),
      verbatimTextOutput("risk_summary"),
      plotOutput("shap_plot", height = "340px"),
      hr(),
      tags$small(
        "Research-Use Disclaimer: This calculator is intended strictly for exploratory research and educational illustration. It has not undergone prospective impact validation and must NOT be used as a standalone clinical decision or ICU escalation trigger. Institutional recalibration is required prior to any local evaluation."
      )
    )
  )
)

server <- function(input, output, session) {
  observeEvent(input$preset_low, {
    updateSelectInput(session, "nyha", selected = 2)
    updateNumericInput(session, "bnp", value = 1200)
    updateNumericInput(session, "crea", value = 72)
    updateRadioButtons(session, "revasc", selected = 1)
    updateNumericInput(session, "hb", value = 142)
  })
  observeEvent(input$preset_high, {
    updateSelectInput(session, "nyha", selected = 4)
    updateNumericInput(session, "bnp", value = 6500)
    updateNumericInput(session, "crea", value = 145)
    updateRadioButtons(session, "revasc", selected = 0)
    updateNumericInput(session, "hb", value = 102)
  })

  res <- reactive({
    compute_prediction(
      as.numeric(input$nyha), as.numeric(input$bnp), as.numeric(input$crea),
      as.numeric(input$revasc), as.numeric(input$hb), input$cal_mode
    )
  })

  output$risk_summary <- renderText({
    r <- res()
    mode_lbl <- if (input$cal_mode == "updated") "Center 2 Locally Updated" else "Center 1 Raw"
    sprintf(
      "Active Mode (%s): %.2f%% (Base Logit = %+.4f)\nCenter 1 Raw Risk          : %.2f%% (Linear Predictor = %+.4f)\nCenter 2 Locally Updated   : %.2f%% (Linear Predictor = %+.4f)",
      mode_lbl, r$p_active * 100, r$base_active, r$p_raw * 100, r$lp_raw, r$p_upd * 100, r$lp_upd
    )
  })

  output$shap_plot <- renderPlot({
    r <- res()
    df <- data.frame(
      Feature = factor(names(r$phi_active), levels = names(r$phi_active)[order(abs(r$phi_active))]),
      Contribution = as.numeric(r$phi_active),
      Direction = ifelse(r$phi_active >= 0, "Increases Risk", "Decreases Risk")
    )
    ttl <- if (input$cal_mode == "updated") "Exact Additive Log-Odds Contributions (Center 2 Updated Scale)" else "Exact Additive Log-Odds Contributions (Center 1 Raw Scale)"
    ggplot(df, aes(x = Feature, y = Contribution, fill = Direction)) +
      geom_col(width = 0.6) +
      geom_hline(yintercept = 0, color = "#333333") +
      coord_flip() +
      scale_fill_manual(values = c("Increases Risk" = "#D95F02", "Decreases Risk" = "#008080")) +
      labs(title = ttl, x = NULL, y = "Log-Odds Contribution") +
      theme_minimal(base_size = 12) +
      theme(legend.position = "bottom")
  })
}

shinyApp(ui = ui, server = server)
