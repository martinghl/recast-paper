# Fig. 5b and c: programs enriched in the top genes of RECAST and of limma-trend.
#   b  characteristic programs enriched in the top 10, all pairs and by compartment
#   c  characteristic and other programs enriched in the top 10, 20, 30 and 50, with the P value of the difference
# Counts above the bars; 95% intervals from the bootstrap over subtypes. Both panels have the same plot width and height;
# the width is solved so that the row fills 4.4-179.6 mm with 6 mm between b's ink and c's.
#
#   Rscript panels_b_c.R
# reads  data/by_signature_length.csv, data/characteristic_programs_by_compartment.csv
# writes out/panels/panel_b.{svg,pdf,png}, out/panels/panel_c.{svg,pdf,png}

suppressMessages({
  library(readr); library(dplyr); library(ggplot2); library(cowplot); library(grid); library(gtable)
  library(svglite); library(ragg)
})
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))

FS <- 7; FAMILY <- "Liberation Sans"
LW <- 0.40 / (0.75 * .pt)                        # ggplot linewidth giving 0.4 pt
ROW_X0 <- 4.4; ROW_X1 <- 179.6; GAP <- 6         # Fig. 5's lower row, mm
PH <- 30                                         # plot height, mm
COLOURS <- c(RECAST = "#4E86B0", `limma-trend` = "#D94801")
fmt_p <- function(p) if (p < 0.1) sprintf("P = %.3f", p) else sprintf("P = %.2f", p)
minus <- function(s) gsub("-", "−", s, fixed = TRUE)

# ---- data ---------------------------------------------------------------------------------------------------------
L <- read_csv(file.path(here, "data", "by_signature_length.csv"), show_col_types = FALSE)
C <- read_csv(file.path(here, "data", "characteristic_programs_by_compartment.csv"), show_col_types = FALSE)
o <- filter(L, top == 10, pairs == "characteristic")
stopifnot(nrow(o) == 1, sum(C$n) == o$n, sum(C$recast) == o$recast, sum(C$limma) == o$limma)

b <- bind_rows(mutate(o, comp = "All"), C) %>% mutate(gi = row_number(), lab = sprintf("%s (%d)", comp, n))
cc <- L %>% mutate(gi = match(top, c(10, 20, 30, 50)) + ifelse(pairs == "other", 4.4, 0), lab = sprintf("Top %d", top))

# ---- the two panels -----------------------------------------------------------------------------------------------
theme_fig <- theme_cowplot(font_size = FS, font_family = FAMILY, line_size = LW) +
  theme(plot.title = element_text(size = FS, face = "bold", hjust = 0, margin = margin(0, 0, 0.6, 0, "mm")),
        plot.subtitle = element_text(size = FS, hjust = 0, margin = margin(0, 0, 1.2, 0, "mm")),
        plot.title.position = "plot", axis.ticks.length = unit(1, "mm"),
        axis.text = element_text(colour = "black"),
        axis.text.x = element_text(angle = 45, hjust = 1, vjust = 1, margin = margin(0.6, 0, 0, 0, "mm")),
        axis.title.y = element_text(margin = margin(0, 1.5, 0, 0, "mm")),
        plot.margin = margin(0.5, 0.5, 0.5, 0.5, "mm"),
        legend.position = "inside", legend.position.inside = c(1, 1), legend.justification = c(1, 1),
        legend.key.size = unit(2.4, "mm"), legend.key.spacing.y = unit(0.6, "mm"),
        legend.text = element_text(size = FS, margin = margin(0, 0, 0, 1, "mm")),
        legend.margin = margin(0, 0, 0, 0), legend.box.spacing = unit(0, "mm"))

bars <- function(d, xlim, ymax, breaks, title, subtitle, legend) {
  q <- bind_rows(transmute(d, x = gi - 0.15, method = "RECAST", k = recast, lo = recast_low, hi = recast_high),
                 transmute(d, x = gi + 0.15, method = "limma-trend", k = limma, lo = limma_low, hi = limma_high)) %>%
    mutate(method = factor(method, names(COLOURS)), label_y = coalesce(hi, k) + 0.8 * ymax / PH)
  stopifnot(max(q$label_y) + 2.5 * ymax / PH < ymax)            # every count below the panel top
  ggplot(q, aes(x, k)) +
    geom_col(aes(fill = method), width = 0.3) +
    geom_errorbar(data = filter(q, !is.na(lo)), aes(ymin = lo, ymax = hi), width = 0.1, linewidth = LW) +
    geom_text(aes(x = x + ifelse(method == "RECAST", -0.05, 0.05), y = label_y, label = k), vjust = 0, size = FS / .pt, family = FAMILY) +
    scale_fill_manual(values = COLOURS, name = NULL, guide = if (legend) "legend" else "none") +
    scale_x_continuous(breaks = d$gi, labels = d$lab, expand = c(0, 0)) +
    scale_y_continuous(breaks = breaks, expand = c(0, 0)) +
    coord_cartesian(xlim = xlim, ylim = c(0, ymax), clip = "off") +
    labs(title = title, subtitle = subtitle, x = NULL, y = "Programs enriched") + theme_fig
}
panel_b <- bars(b, c(0.4, nrow(b) + 0.6), 75, seq(0, 60, 20), "Characteristic programs, top 10 genes",
                minus(sprintf("Difference %+.1f points (95%% CI %.1f to %.1f); %s", o$diff, o$low, o$high, fmt_p(o$p))), TRUE)
YC <- 112
panel_c <- bars(cc, c(0.1, 9.0), YC, seq(0, 100, 20), "Characteristic and other programs by signature length",
                sprintf("Of %d characteristic and %s other pairs", cc$n[cc$pairs == "characteristic"][1],
                        formatC(cc$n[cc$pairs == "other"][1], big.mark = ",", format = "d")), FALSE) +
  annotate("text", x = c(0.3, cc$gi), y = 102.5, label = c("P", sub("P = ", "", sapply(cc$p, fmt_p))),        # one row of P values
           size = FS / .pt, family = FAMILY, vjust = 0) +
  annotate("text", x = c(2.5, 6.9), y = -11.17 * YC / PH, label = c("Characteristic", "Other"), size = FS / .pt,
           family = FAMILY)

# ---- exact sizes: one plot width for both panels, the row filled ----------------------------------------------------
svglite::svglite(tempfile(fileext = ".svg"), width = 7.2, height = 3)          # text metrics as the SVGs will have them
G <- list(panel_b = ggplotGrob(panel_b), panel_c = ggplotGrob(panel_c))
panel_of <- function(g) g$layout[g$layout$name == "panel", ]
mm_w <- function(g, i) sum(convertWidth(g$widths[i], "mm", valueOnly = TRUE))
mm_h <- function(g, i) sum(convertHeight(g$heights[i], "mm", valueOnly = TRUE))
row_p <- panel_of(G$panel_b)$t
stopifnot(row_p == panel_of(G$panel_c)$t, nrow(G$panel_b) == nrow(G$panel_c))
for (i in setdiff(seq_len(nrow(G$panel_b)), row_p)) {          # rows above and below the plots: the larger of the two
  h <- max(sapply(G, mm_h, i))
  for (k in names(G)) G[[k]]$heights[i] <- unit(h, "mm")
}
left <- sapply(G, function(g) mm_w(g, seq_len(panel_of(g)$l - 1))) - 0.5       # without the left margin
W <- (ROW_X1 - ROW_X0 - GAP - sum(left)) / 2
for (k in names(G)) {
  p <- panel_of(G[[k]])
  G[[k]]$widths[p$l] <- unit(W, "mm"); G[[k]]$heights[p$t] <- unit(PH, "mm")
}
width <- sapply(G, function(g) mm_w(g, seq_along(g$widths))) / 25.4
height <- sapply(G, function(g) mm_h(g, seq_along(g$heights))) / 25.4
invisible(dev.off())

OUT <- file.path(here, "out", "panels")
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
for (k in names(G)) {
  f <- file.path(OUT, k); w <- width[[k]]; h <- height[[k]]
  svglite::svglite(paste0(f, ".svg"), width = w, height = h); grid.draw(G[[k]]); invisible(dev.off())
  cairo_pdf(paste0(f, ".pdf"), width = w, height = h); grid.draw(G[[k]]); invisible(dev.off())
  ragg::agg_png(paste0(f, ".png"), width = w, height = h, units = "in", res = 600, background = "white")
  grid.draw(G[[k]]); invisible(dev.off())
}
