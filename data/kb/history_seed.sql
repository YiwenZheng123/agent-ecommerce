-- ch03 seed history conversations for conversation mining (cli seed-history).
-- Explicit conversation ids 900001-900030 keep them clear of real conversations. English only.
-- Dedup groups (read by evals/run_kb_dedup_probe.py): the conversations of one group ask the same question
-- in different words, so their mined pairs should merge into one knowledge item. `known` lists section_path
-- fragments of the document chunks that already answer it (all ten topics are already in the KB).
-- 900013-900024 (order lookups, chitchat, unanswered questions) should yield no pairs and are in no group.
-- dedup-group delivery-charges: 900001 900002 900003 | known: What are the delivery charges; Regional delivery fees and times
-- dedup-group return-window: 900004 900005 900006 | known: What is your return policy; Return window; Handling returns
-- dedup-group refund-timing: 900007 900008 900009 | known: How long does a refund take; Refund timing and method
-- dedup-group invoice: 900010 900011 900012 | known: Can I get an invoice
-- dedup-group payment-methods: 900025 | known: Which payment methods
-- dedup-group exchanges: 900026 | known: Can I exchange an item; Policy > Exchanges
-- dedup-group warranty: 900027 | known: What warranty do your products have; Warranty claims
-- dedup-group gift-cards: 900028 | known: How do gift cards work
-- dedup-group international-delivery: 900029 | known: Do you deliver internationally
-- dedup-group cancel-order: 900030 | known: How do I cancel my order; Order changes and cancellations
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900001, 'seed-history-01', '已结束', '2026-10-01 15:00:00', '2026-10-01 15:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900001, 'user', 'Hi, how much is postage?', NULL, NULL, '2026-10-01 15:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900001, 'assistant', 'Standard delivery costs 4.99 USD. Orders over 50 USD qualify for free standard delivery.', NULL, NULL, '2026-10-01 15:02:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900002, 'seed-history-02', '已结束', '2026-10-01 21:00:00', '2026-10-01 21:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900002, 'user', 'What does shipping cost for a small order?', NULL, NULL, '2026-10-01 21:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900002, 'assistant', 'Shipping is 4.99 USD for standard delivery, and it is free once your order is over 50 USD.', NULL, NULL, '2026-10-01 21:02:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900003, 'seed-history-03', '已结束', '2026-10-02 03:00:00', '2026-10-02 03:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900003, 'user', 'Is there a delivery fee?', NULL, NULL, '2026-10-02 03:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900003, 'assistant', 'Yes, the standard delivery fee is 4.99 USD. If your order total is over 50 USD, standard delivery is free.', NULL, NULL, '2026-10-02 03:02:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900003, 'user', 'Great, thanks.', NULL, NULL, '2026-10-02 03:03:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900003, 'assistant', 'You''re welcome!', NULL, NULL, '2026-10-02 03:04:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900004, 'seed-history-04', '已结束', '2026-10-02 09:00:00', '2026-10-02 09:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900004, 'user', 'How long do I have to return something?', NULL, NULL, '2026-10-02 09:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900004, 'assistant', 'You can return most items within 30 days of delivery. They must be unused and in the original packaging.', NULL, NULL, '2026-10-02 09:02:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900005, 'seed-history-05', '已结束', '2026-10-02 15:00:00', '2026-10-02 15:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900005, 'user', 'What''s the deadline for sending an item back?', NULL, NULL, '2026-10-02 15:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900005, 'assistant', 'Returns are accepted within 30 days of delivery, as long as the item is unused and in its original packaging.', NULL, NULL, '2026-10-02 15:02:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900006, 'seed-history-06', '已结束', '2026-10-02 21:00:00', '2026-10-02 21:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900006, 'user', 'I got a jacket two weeks ago. Is it too late to return it?', NULL, NULL, '2026-10-02 21:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900006, 'assistant', 'Not at all. Most items can be returned within 30 days of delivery, provided they are unused and in the original packaging.', NULL, NULL, '2026-10-02 21:02:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900006, 'user', 'Perfect, I''ll start a return.', NULL, NULL, '2026-10-02 21:03:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900007, 'seed-history-07', '已结束', '2026-10-03 03:00:00', '2026-10-03 03:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900007, 'user', 'How long does a refund take?', NULL, NULL, '2026-10-03 03:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900007, 'assistant', 'Refunds go back to your original payment method within 5 to 7 business days after we receive the returned item.', NULL, NULL, '2026-10-03 03:02:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900008, 'seed-history-08', '已结束', '2026-10-03 09:00:00', '2026-10-03 09:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900008, 'user', 'When will I get my money back after returning an item?', NULL, NULL, '2026-10-03 09:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900008, 'assistant', 'Once the returned item reaches us, the refund is issued to the original payment method within 5 to 7 business days.', NULL, NULL, '2026-10-03 09:02:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900009, 'seed-history-09', '已结束', '2026-10-03 15:00:00', '2026-10-03 15:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900009, 'user', 'How many days until a refund shows up on my card?', NULL, NULL, '2026-10-03 15:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900009, 'assistant', 'It takes 5 to 7 business days after we receive the return. The money goes back to the card you paid with.', NULL, NULL, '2026-10-03 15:02:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900010, 'seed-history-10', '已结束', '2026-10-03 21:00:00', '2026-10-03 21:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900010, 'user', 'Can I get an invoice for my purchase?', NULL, NULL, '2026-10-03 21:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900010, 'assistant', 'Yes. An invoice is emailed with your order confirmation, and you can also download a copy from the order details page.', NULL, NULL, '2026-10-03 21:02:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900011, 'seed-history-11', '已结束', '2026-10-04 03:00:00', '2026-10-04 03:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900011, 'user', 'Where do I find my receipt?', NULL, NULL, '2026-10-04 03:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900011, 'assistant', 'Your invoice is attached to the order confirmation email. You can download another copy any time from the order details page.', NULL, NULL, '2026-10-04 03:02:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900012, 'seed-history-12', '已结束', '2026-10-04 09:00:00', '2026-10-04 09:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900012, 'user', 'I need a bill for my company expenses, how do I get one?', NULL, NULL, '2026-10-04 09:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900012, 'assistant', 'You can download the invoice from the order details page of your account. It is also emailed with the order confirmation.', NULL, NULL, '2026-10-04 09:02:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900013, 'seed-history-13', '已结束', '2026-10-04 15:00:00', '2026-10-04 15:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900013, 'user', 'Where is my order 1003?', NULL, NULL, '2026-10-04 15:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900013, 'assistant', NULL, '[{"id": "call_seed_13", "name": "query_order", "args": {"order_id": "1003"}}]', NULL, '2026-10-04 15:02:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900013, 'tool', '{"ok": true, "order_id": "1003"}', NULL, 'call_seed_13', '2026-10-04 15:03:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900013, 'assistant', 'Your order 1003 has shipped and is on its way.', NULL, NULL, '2026-10-04 15:04:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900014, 'seed-history-14', '已结束', '2026-10-04 21:00:00', '2026-10-04 21:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900014, 'user', 'Has order 1005 been delivered yet?', NULL, NULL, '2026-10-04 21:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900014, 'assistant', NULL, '[{"id": "call_seed_14", "name": "query_order", "args": {"order_id": "1005"}}]', NULL, '2026-10-04 21:02:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900014, 'tool', '{"ok": true, "order_id": "1005"}', NULL, 'call_seed_14', '2026-10-04 21:03:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900014, 'assistant', 'Order 1005 was delivered yesterday.', NULL, NULL, '2026-10-04 21:04:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900015, 'seed-history-15', '已结束', '2026-10-05 03:00:00', '2026-10-05 03:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900015, 'user', 'Can you check the tracking for order 1007?', NULL, NULL, '2026-10-05 03:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900015, 'assistant', NULL, '[{"id": "call_seed_15", "name": "query_logistics", "args": {"order_id": "1007"}}]', NULL, '2026-10-05 03:02:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900015, 'tool', '{"ok": true, "order_id": "1007"}', NULL, 'call_seed_15', '2026-10-05 03:03:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900015, 'assistant', 'Order 1007 is in transit with tracking number SF1234567890. It should arrive in 2 days.', NULL, NULL, '2026-10-05 03:04:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900016, 'seed-history-16', '已结束', '2026-10-05 09:00:00', '2026-10-05 09:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900016, 'user', 'What is the status of my order 1009?', NULL, NULL, '2026-10-05 09:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900016, 'assistant', NULL, '[{"id": "call_seed_16", "name": "query_order", "args": {"order_id": "1009"}}]', NULL, '2026-10-05 09:02:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900016, 'tool', '{"ok": true, "order_id": "1009"}', NULL, 'call_seed_16', '2026-10-05 09:03:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900016, 'assistant', 'Order 1009 is paid and waiting to be packed.', NULL, NULL, '2026-10-05 09:04:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900017, 'seed-history-17', '已结束', '2026-10-05 15:00:00', '2026-10-05 15:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900017, 'user', 'My phone number is 13800001011, where is my parcel?', NULL, NULL, '2026-10-05 15:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900017, 'assistant', NULL, '[{"id": "call_seed_17", "name": "query_order", "args": {"order_id": "1011"}}]', NULL, '2026-10-05 15:02:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900017, 'tool', '{"ok": true, "order_id": "1011"}', NULL, 'call_seed_17', '2026-10-05 15:03:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900017, 'assistant', 'I found order 1011 under that number. It is out for delivery today.', NULL, NULL, '2026-10-05 15:04:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900018, 'seed-history-18', '已结束', '2026-10-05 21:00:00', '2026-10-05 21:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900018, 'user', 'Order 1013 still hasn''t arrived.', NULL, NULL, '2026-10-05 21:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900018, 'assistant', NULL, '[{"id": "call_seed_18", "name": "query_logistics", "args": {"order_id": "1013"}}]', NULL, '2026-10-05 21:02:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900018, 'tool', '{"ok": true, "order_id": "1013"}', NULL, 'call_seed_18', '2026-10-05 21:03:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900018, 'assistant', 'Order 1013 left the warehouse on Monday and is in transit. It should reach you by Friday.', NULL, NULL, '2026-10-05 21:04:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900019, 'seed-history-19', '已结束', '2026-10-06 03:00:00', '2026-10-06 03:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900019, 'user', 'Hello!', NULL, NULL, '2026-10-06 03:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900019, 'assistant', 'Hi there! How can I help you today?', NULL, NULL, '2026-10-06 03:02:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900019, 'user', 'Just saying hi.', NULL, NULL, '2026-10-06 03:03:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900019, 'assistant', 'Have a lovely day!', NULL, NULL, '2026-10-06 03:04:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900020, 'seed-history-20', '已结束', '2026-10-06 09:00:00', '2026-10-06 09:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900020, 'user', 'Are you a robot?', NULL, NULL, '2026-10-06 09:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900020, 'assistant', 'I''m Ava, the Acme Store virtual assistant. Happy to help with anything about your shopping.', NULL, NULL, '2026-10-06 09:02:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900021, 'seed-history-21', '已结束', '2026-10-06 15:00:00', '2026-10-06 15:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900021, 'user', 'Thanks for the help yesterday!', NULL, NULL, '2026-10-06 15:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900021, 'assistant', 'You''re very welcome. Glad I could help!', NULL, NULL, '2026-10-06 15:02:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900022, 'seed-history-22', '已结束', '2026-10-06 21:00:00', '2026-10-06 21:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900022, 'user', 'What''s the weather like where you are?', NULL, NULL, '2026-10-06 21:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900022, 'assistant', 'I don''t have a window, I''m afraid! Is there anything I can help you with in the store?', NULL, NULL, '2026-10-06 21:02:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900023, 'seed-history-23', '已结束', '2026-10-07 03:00:00', '2026-10-07 03:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900023, 'user', 'Do you price match other stores?', NULL, NULL, '2026-10-07 03:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900023, 'assistant', 'I''m sorry, I don''t have information about that. I''ll pass your question to a colleague who can help.', NULL, NULL, '2026-10-07 03:02:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900024, 'seed-history-24', '已结束', '2026-10-07 09:00:00', '2026-10-07 09:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900024, 'user', 'Can I pick up my order in person at a store?', NULL, NULL, '2026-10-07 09:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900024, 'assistant', 'I''m not sure about that, sorry. Let me transfer you to a human agent.', NULL, NULL, '2026-10-07 09:02:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900025, 'seed-history-25', '已结束', '2026-10-07 15:00:00', '2026-10-07 15:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900025, 'user', 'Which payment methods do you accept?', NULL, NULL, '2026-10-07 15:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900025, 'assistant', 'We accept Visa, Mastercard, American Express, PayPal and Apple Pay.', NULL, NULL, '2026-10-07 15:02:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900026, 'seed-history-26', '已结束', '2026-10-07 21:00:00', '2026-10-07 21:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900026, 'user', 'Can I swap a shirt for a different size?', NULL, NULL, '2026-10-07 21:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900026, 'assistant', 'Yes. Request an exchange within 30 days of delivery and we will send the replacement once the original item arrives back at our warehouse.', NULL, NULL, '2026-10-07 21:02:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900027, 'seed-history-27', '已结束', '2026-10-08 03:00:00', '2026-10-08 03:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900027, 'user', 'Does the warranty cover a headphone I dropped?', NULL, NULL, '2026-10-08 03:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900027, 'assistant', 'Electronics come with a 12 month limited warranty that covers manufacturing defects. Accidental damage like a drop is not covered.', NULL, NULL, '2026-10-08 03:02:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900028, 'seed-history-28', '已结束', '2026-10-08 09:00:00', '2026-10-08 09:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900028, 'user', 'Do gift cards expire?', NULL, NULL, '2026-10-08 09:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900028, 'assistant', 'No, gift cards never expire. They are sent by email and you enter the code at checkout to apply the balance.', NULL, NULL, '2026-10-08 09:02:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900029, 'seed-history-29', '已结束', '2026-10-08 15:00:00', '2026-10-08 15:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900029, 'user', 'Do you ship abroad?', NULL, NULL, '2026-10-08 15:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900029, 'assistant', 'Yes, we deliver to over 40 countries. International delivery usually takes 7 to 14 business days.', NULL, NULL, '2026-10-08 15:02:00');
INSERT INTO conversations (id, user_id, status, created_at, updated_at) VALUES (900030, 'seed-history-30', '已结束', '2026-10-08 21:00:00', '2026-10-08 21:00:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900030, 'user', 'I ordered by mistake. Can I cancel?', NULL, NULL, '2026-10-08 21:01:00');
INSERT INTO messages (conversation_id, role, content, tool_calls, tool_call_id, created_at) VALUES (900030, 'assistant', 'An order can be cancelled for a full refund before it is dispatched. Once it has been dispatched, please use the return process instead.', NULL, NULL, '2026-10-08 21:02:00');
