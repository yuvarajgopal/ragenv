-- Central property registry schema.
-- Run once on your MySQL server:
--   mysql -u root -p < schema.sql

CREATE DATABASE IF NOT EXISTS config_registry
    CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;

USE config_registry;

-- Stores every key=value entry from every .properties / .vmargs file.
-- category mirrors the filename stem: host | port | memory | vmarg | common | …
CREATE TABLE IF NOT EXISTS property_registry (
    id          INT UNSIGNED  AUTO_INCREMENT PRIMARY KEY,
    app         VARCHAR(128)  NOT NULL,
    prop_key    VARCHAR(255)  NOT NULL,
    value       VARCHAR(1024) NOT NULL,
    category    VARCHAR(64)   NOT NULL DEFAULT 'property',
    source_file VARCHAR(255)  NOT NULL,
    updated_at  TIMESTAMP     NOT NULL DEFAULT CURRENT_TIMESTAMP
                                       ON UPDATE CURRENT_TIMESTAMP,
    UNIQUE KEY uq_app_key (app, prop_key)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
