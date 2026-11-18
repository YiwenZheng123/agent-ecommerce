-- =============================================================
-- ch06 · tickets 加两列:order_id(退款单关联订单)、refund_reason(退款原因枚举值)
-- 幂等:列已存在则跳过,可重复执行(也会在全新卷的 docker-entrypoint-initdb.d 里跑,01_schema.sql 之后)
-- 用 information_schema + PREPARE,不依赖存储过程和 DELIMITER
-- =============================================================

SET NAMES utf8mb4;

SET @has_order_id = (
  SELECT COUNT(*) FROM information_schema.COLUMNS
  WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'tickets' AND COLUMN_NAME = 'order_id'
);
SET @has_refund_reason = (
  SELECT COUNT(*) FROM information_schema.COLUMNS
  WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'tickets' AND COLUMN_NAME = 'refund_reason'
);

SET @ddl = IF(@has_order_id = 0 AND @has_refund_reason = 0,
  'ALTER TABLE tickets ADD COLUMN order_id VARCHAR(12) NULL COMMENT ''退款单关联订单号'', ADD COLUMN refund_reason VARCHAR(32) NULL COMMENT ''退款原因枚举值''',
  IF(@has_order_id = 0,
    'ALTER TABLE tickets ADD COLUMN order_id VARCHAR(12) NULL COMMENT ''退款单关联订单号''',
    IF(@has_refund_reason = 0,
      'ALTER TABLE tickets ADD COLUMN refund_reason VARCHAR(32) NULL COMMENT ''退款原因枚举值''',
      'SELECT 1')));

PREPARE stmt FROM @ddl;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;
