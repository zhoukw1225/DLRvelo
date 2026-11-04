rm(list = ls())
gc()
args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
if (length(file_arg) > 0) {
  script_dir <- dirname(normalizePath(sub("^--file=", "", file_arg[1]), winslash = "/"))
} else if (!is.null(sys.frames()[[1]]$ofile)) {
  script_dir <- dirname(normalizePath(sys.frames()[[1]]$ofile, winslash = "/"))
} else {
  script_dir <- normalizePath(getwd(), winslash = "/")
}
source(file.path(script_dir, "preprocess_dynamic_lr_common.R"))
preprocess_dynamic_lr_geometry("spiral")
