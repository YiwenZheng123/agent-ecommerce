-- =============================================================
-- ch07 · 分层上下文 · 建表 DDL(第二步,依赖 06_ch07_context.sql)
-- DDL 内容为用户给出的原文;ALTER 外壳按 05_ch06_tickets.sql 的方式判断列是否存在,
-- CREATE TABLE IF NOT EXISTS 本身幂等,可重复执行
-- =============================================================

SET NAMES utf8mb4;

SET @has_layer1 = (
  SELECT COUNT(*) FROM information_schema.COLUMNS
  WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'conversations' AND COLUMN_NAME = 'layer1_from_msg_id'
);

SET @ddl = IF(@has_layer1 = 0,
  'ALTER TABLE conversations
  ADD COLUMN layer1_from_msg_id BIGINT UNSIGNED NULL
    COMMENT ''层1(原文)起点;此 id 之后原样,之前渲染成半压形态''
    AFTER summary_upto_msg_id',
  'SELECT 1');

PREPARE stmt FROM @ddl;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

CREATE TABLE IF NOT EXISTS conversation_summaries (
  id              BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  conversation_id BIGINT UNSIGNED NOT NULL,
  seq             INT             NOT NULL COMMENT '第几段,从 1 开始',
  from_msg_id     BIGINT UNSIGNED NOT NULL COMMENT '这段覆盖的消息区间,闭区间',
  upto_msg_id     BIGINT UNSIGNED NOT NULL,
  content         TEXT            NOT NULL,
  created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  UNIQUE KEY uk_conv_seq (conversation_id, seq),
  KEY idx_conv_upto (conversation_id, upto_msg_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='分段摘要,一段一行只追加';
