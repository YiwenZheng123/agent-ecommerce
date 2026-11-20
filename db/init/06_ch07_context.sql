-- =============================================================
-- ch07 · 会话上下文管理 · 建表 DDL(第一步,共两步)
-- DDL 内容为用户给出的原文;外壳按 05_ch06_tickets.sql 的方式包一层 information_schema + PREPARE,
-- 列已存在则跳过,可重复执行(也会在全新卷的 docker-entrypoint-initdb.d 里跑)
-- =============================================================

SET NAMES utf8mb4;

SET @has_summary = (
  SELECT COUNT(*) FROM information_schema.COLUMNS
  WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'conversations' AND COLUMN_NAME = 'summary'
);
SET @has_summary_upto = (
  SELECT COUNT(*) FROM information_schema.COLUMNS
  WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'conversations' AND COLUMN_NAME = 'summary_upto_msg_id'
);

SET @ddl = IF(@has_summary = 0 AND @has_summary_upto = 0,
  'ALTER TABLE conversations
  ADD COLUMN summary             TEXT            NULL COMMENT ''最近几段梗概拼成的投影,拼装时跟证据一起挂在用户那句之后'' AFTER status,
  ADD COLUMN summary_upto_msg_id BIGINT UNSIGNED NULL COMMENT ''摘要已覆盖到哪条消息,滑窗从其后接原文'' AFTER summary',
  IF(@has_summary = 0,
    'ALTER TABLE conversations
  ADD COLUMN summary             TEXT            NULL COMMENT ''最近几段梗概拼成的投影,拼装时跟证据一起挂在用户那句之后'' AFTER status',
    IF(@has_summary_upto = 0,
      'ALTER TABLE conversations
  ADD COLUMN summary_upto_msg_id BIGINT UNSIGNED NULL COMMENT ''摘要已覆盖到哪条消息,滑窗从其后接原文'' AFTER summary',
      'SELECT 1')));

PREPARE stmt FROM @ddl;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;
