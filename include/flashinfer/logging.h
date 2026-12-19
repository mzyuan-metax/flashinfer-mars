/*
 * Copyright (c) 2025 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef FLASHINFER_LOGGING_H_
#define FLASHINFER_LOGGING_H_

#include <spdlog/sinks/rotating_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <iomanip>
#include <sstream>

#define FLASHINFER_LOG_TRACE(...) spdlog::trace(__VA_ARGS__)
#define FLASHINFER_LOG_DEBUG(...) spdlog::debug(__VA_ARGS__)
#define FLASHINFER_LOG_INFO(...) spdlog::info(__VA_ARGS__)
#define FLASHINFER_LOG_WARN(...) spdlog::warn(__VA_ARGS__)
#define FLASHINFER_LOG_ERROR(...) spdlog::error(__VA_ARGS__)
#define FLASHINFER_LOG_CRITICAL(...) spdlog::critical(__VA_ARGS__)
#define FLASHINFER_SET_LOG_LEVEL(level_str, ...) \
  flashinfer::logging::set_log_level(spdlog::level::from_str(level_str), ##__VA_ARGS__)

namespace flashinfer {

namespace logging {

/**
 * @brief Configures the global logging settings for FlashInfer.
 * * This function initializes a default logger with a console sink and an optional
 * rotating file sink. It sets the logging threshold and ensures that directories
 * for file logs are created automatically.
 * * @param lvl The logging severity level (e.g., spdlog::level::debug, spdlog::level::info).
 * @param enable_file_logging If true, logs will also be saved to
 * "log/spdlog/flashinfer_TIMESTAMP.log".
 * * @usage
 * // 1. Basic console logging at INFO level
 * FLASHINFER_SET_LOG_LEVEL("info");
 * * // 2. Enable DEBUG logging on both console and a timestamped file
 * FLASHINFER_SET_LOG_LEVEL("debug", true);
 * * // 3. Log a message using the configured settings
 * FLASHINFER_LOG_TRACE("Target value: {}", value);
 */
inline void set_log_level(spdlog::level::level_enum lvl, bool enable_file_logging = false) {
  // 1. Define a uniform log format
  auto fmt = "[%Y-%m-%d %H:%M:%S.%f] [%n] [%^%l%$] %v";
  std::vector<spdlog::sink_ptr> sinks;

  // 2. Console Output Sink
  auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
  console_sink->set_pattern(fmt);
  console_sink->set_level(lvl);
  sinks.push_back(console_sink);

  // 3. Optional: File Output Sink
  if (enable_file_logging) {
    auto now = std::chrono::system_clock::now();
    auto in_time_t = std::chrono::system_clock::to_time_t(now);

    std::stringstream ss;
    // Format: log/spdlog/flashinfer_2026-01-23_14-30-05.log
    ss << "flashinfer_" << std::put_time(std::localtime(&in_time_t), "%Y-%m-%d_%H-%M-%S") << ".log";
    std::string filename = ss.str();

    // Create a rotating log: 5MB max size, keep 3 rotated files
    auto file_sink =
        std::make_shared<spdlog::sinks::rotating_file_sink_mt>(filename, 1024 * 1024 * 5, 3);
    file_sink->set_pattern(fmt);
    file_sink->set_level(lvl);
    sinks.push_back(file_sink);
  }

  // 4. Construct and Apply Logger
  auto logger = std::make_shared<spdlog::logger>("flashinfer", sinks.begin(), sinks.end());

  // Crucial: Sync the logger's own level with the sinks
  logger->set_level(lvl);

  // Set as the global default logger
  spdlog::set_default_logger(logger);

  spdlog::flush_on(
      spdlog::level::info);  // Flush on INFO level to ensure logs are written to disk immediately
}

}  // namespace logging

}  // namespace flashinfer

#endif  // FLASHINFER_LOGGING_H_
