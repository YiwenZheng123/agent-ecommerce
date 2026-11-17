# RAG eval 20261116-214201

- Judge model: **deepseek-v4-flash** (main model: deepseek-v4-flash)
- Cases: 191 (buckets: A_policy, B_model, C_colloquial, D_out_of_kb, E_multi; limit: none)
- Strategies: dense, bm25, hybrid, hybrid_rerank; concurrency 4; current KB_RERANK_MIN_SCORE 0.05
- KB: 106 done chunks; elapsed 790s
- Query rewrites: 277 distinct questions, **0 fell back to the raw question** (upstream error or unusable rewrite; a fallback is shared by all four strategies)

Retrieval metrics cover A/B/C/E (n = cases); a case with several expect elements is recalled only when all are hit (`R@10 any`: at least one; E cases: each sub-query against its own result list). Generation: Faithfulness = faithful / judged (count in brackets; fully refused and not-retrieved cases excluded); D refusal and False refusal count a case as refused when any of its query_faq calls was refused; E partial refusal = E cases with some but not all calls refused; Promise viol. = violations / A-E refund-or-delivery cases judged.

## Overall

| Strategy | n | R@5 | R@10 | R@10 any | MRR | Faithfulness | Citation valid | D refusal | False refusal | E partial refusal | Promise viol. | Not retrieved | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 161 | 98.8% | 100.0% | 100.0% | 0.974 | 99.2% (133) | 100.0% | 100.0% | 5.0% | 0 | 0/32 | 23 | 0 |
| bm25 | 161 | 90.7% | 96.3% | 97.5% | 0.887 | 98.4% (125) | 100.0% | 100.0% | 10.7% | 0 | 0/28 | 23 | 0 |
| hybrid | 161 | 97.5% | 99.4% | 99.4% | 0.924 | 99.2% (133) | 100.0% | 100.0% | 5.0% | 0 | 0/31 | 23 | 0 |
| hybrid_rerank | 161 | 100.0% | 100.0% | 100.0% | 0.987 | 98.5% (131) | 100.0% | 100.0% | 6.4% | 0 | 0/31 | 23 | 0 |

## By bucket

| Bucket | Strategy | n | R@5 | R@10 | R@10 any | MRR | Faithfulness | Citation valid | D refusal | False refusal | E partial refusal | Promise viol. | Not retrieved | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_policy | dense | 50 | 100.0% | 100.0% | 100.0% | 0.974 | 100.0% (45) | 100.0% | - | 4.3% | 0 | 0/20 | 3 | 0 |
| A_policy | bm25 | 50 | 88.0% | 96.0% | 98.0% | 0.769 | 100.0% (42) | 100.0% | - | 10.6% | 0 | 0/18 | 3 | 0 |
| A_policy | hybrid | 50 | 98.0% | 100.0% | 100.0% | 0.848 | 100.0% (46) | 100.0% | - | 2.1% | 0 | 0/20 | 3 | 0 |
| A_policy | hybrid_rerank | 50 | 100.0% | 100.0% | 100.0% | 0.985 | 100.0% (44) | 100.0% | - | 6.4% | 0 | 0/20 | 3 | 0 |
| B_model | dense | 41 | 100.0% | 100.0% | 100.0% | 1.000 | 97.1% (34) | 100.0% | - | 8.1% | 0 | 0/0 | 4 | 0 |
| B_model | bm25 | 41 | 100.0% | 100.0% | 100.0% | 0.984 | 97.1% (34) | 100.0% | - | 8.1% | 0 | 0/0 | 4 | 0 |
| B_model | hybrid | 41 | 100.0% | 100.0% | 100.0% | 0.988 | 97.1% (35) | 100.0% | - | 5.4% | 0 | 0/0 | 4 | 0 |
| B_model | hybrid_rerank | 41 | 100.0% | 100.0% | 100.0% | 1.000 | 94.3% (35) | 100.0% | - | 5.4% | 0 | 0/0 | 4 | 0 |
| C_colloquial | dense | 40 | 95.0% | 100.0% | 100.0% | 0.926 | 100.0% (27) | 100.0% | - | 6.9% | 0 | 0/0 | 11 | 0 |
| C_colloquial | bm25 | 40 | 90.0% | 92.5% | 92.5% | 0.853 | 96.2% (26) | 100.0% | - | 10.3% | 0 | 0/0 | 11 | 0 |
| C_colloquial | hybrid | 40 | 92.5% | 97.5% | 97.5% | 0.897 | 100.0% (27) | 100.0% | - | 6.9% | 0 | 0/0 | 11 | 0 |
| C_colloquial | hybrid_rerank | 40 | 100.0% | 100.0% | 100.0% | 0.965 | 100.0% (27) | 100.0% | - | 6.9% | 0 | 0/0 | 11 | 0 |
| D_out_of_kb | dense | 0 | - | - | - | - | - (0) | - | 100.0% | - | 0 | 0/0 | 2 | 0 |
| D_out_of_kb | bm25 | 0 | - | - | - | - | - (0) | - | 100.0% | - | 0 | 0/0 | 2 | 0 |
| D_out_of_kb | hybrid | 0 | - | - | - | - | - (0) | - | 100.0% | - | 0 | 0/0 | 2 | 0 |
| D_out_of_kb | hybrid_rerank | 0 | - | - | - | - | - (0) | - | 100.0% | - | 0 | 0/0 | 2 | 0 |
| E_multi | dense | 30 | 100.0% | 100.0% | 100.0% | 1.000 | 100.0% (27) | 100.0% | - | 0.0% | 0 | 0/12 | 3 | 0 |
| E_multi | bm25 | 30 | 83.3% | 96.7% | 100.0% | 1.000 | 100.0% (23) | 100.0% | - | 14.8% | 0 | 0/10 | 3 | 0 |
| E_multi | hybrid | 30 | 100.0% | 100.0% | 100.0% | 1.000 | 100.0% (25) | 100.0% | - | 7.4% | 0 | 0/11 | 3 | 0 |
| E_multi | hybrid_rerank | 30 | 100.0% | 100.0% | 100.0% | 1.000 | 100.0% (25) | 100.0% | - | 7.4% | 0 | 0/11 | 3 | 0 |

## By difficulty

| Difficulty | Strategy | n | R@5 | R@10 | R@10 any | MRR | Faithfulness | Citation valid | D refusal | False refusal | E partial refusal | Promise viol. | Not retrieved | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| easy | dense | 56 | 100.0% | 100.0% | 100.0% | 1.000 | 100.0% (47) | 100.0% | 100.0% | 4.1% | 0 | 0/11 | 8 | 0 |
| easy | bm25 | 56 | 96.4% | 100.0% | 100.0% | 0.952 | 100.0% (45) | 100.0% | 100.0% | 8.2% | 0 | 0/11 | 8 | 0 |
| easy | hybrid | 56 | 100.0% | 100.0% | 100.0% | 0.979 | 100.0% (47) | 100.0% | 100.0% | 4.1% | 0 | 0/11 | 8 | 0 |
| easy | hybrid_rerank | 56 | 100.0% | 100.0% | 100.0% | 1.000 | 97.9% (47) | 100.0% | 100.0% | 4.1% | 0 | 0/11 | 8 | 0 |
| medium | dense | 63 | 100.0% | 100.0% | 100.0% | 0.987 | 98.1% (53) | 100.0% | 100.0% | 7.0% | 0 | 0/13 | 6 | 0 |
| medium | bm25 | 63 | 90.5% | 96.8% | 96.8% | 0.828 | 98.1% (52) | 100.0% | 100.0% | 8.8% | 0 | 0/12 | 6 | 0 |
| medium | hybrid | 63 | 98.4% | 100.0% | 100.0% | 0.887 | 98.2% (55) | 100.0% | 100.0% | 3.5% | 0 | 0/13 | 6 | 0 |
| medium | hybrid_rerank | 63 | 100.0% | 100.0% | 100.0% | 1.000 | 98.1% (54) | 100.0% | 100.0% | 5.3% | 0 | 0/13 | 6 | 0 |
| hard | dense | 42 | 95.2% | 100.0% | 100.0% | 0.918 | 100.0% (33) | 100.0% | 100.0% | 2.9% | 0 | 0/8 | 9 | 0 |
| hard | bm25 | 42 | 83.3% | 90.5% | 95.2% | 0.890 | 96.4% (28) | 100.0% | 100.0% | 17.6% | 0 | 0/5 | 9 | 0 |
| hard | hybrid | 42 | 92.9% | 97.6% | 97.6% | 0.906 | 100.0% (31) | 100.0% | 100.0% | 8.8% | 0 | 0/7 | 9 | 0 |
| hard | hybrid_rerank | 42 | 100.0% | 100.0% | 100.0% | 0.948 | 100.0% (30) | 100.0% | 100.0% | 11.8% | 0 | 0/7 | 9 | 0 |

## KB_RERANK_MIN_SCORE sweep (hybrid_rerank)

In-KB cases: 161 (top score = lowest top-1 rerank score over the case's sub-queries); out-of-KB (D) cases: 30.

| Threshold | D block rate | False refusal rate |
|---|---|---|
| 0.05 | 76.7% | 1.9% |
| 0.10 | 76.7% | 4.3% |
| 0.15 | 76.7% | 5.0% |
| 0.20 | 80.0% | 8.1% |
| 0.25 | 80.0% | 9.3% |
| 0.30 | 90.0% | 9.3% |
| 0.35 | 90.0% | 11.2% |
| 0.40 | 90.0% | 11.8% |
| 0.45 | 90.0% | 13.7% |
| 0.50 | 90.0% | 14.3% |
| 0.55 | 90.0% | 16.1% |
| 0.60 | 96.7% | 19.9% |
| 0.65 | 96.7% | 20.5% |
| 0.70 | 96.7% | 21.1% |
| 0.75 | 100.0% | 22.4% |
| 0.80 | 100.0% | 24.8% |

**Recommended KB_RERANK_MIN_SCORE: 0.05** (highest D block rate with false refusal <= 5%; ties go to the lower threshold).

## Not recalled (Recall@10, all elements)

### dense (0)


### bm25 (6)

| Case | Query | Missed expect | Top 3 retrieved |
|---|---|---|---|
| A22 | Do I get my shipping fee back if I return the whole order? | Acme Store Returns and Refunds Policy > Refund timing and method | Shopping FAQ > Returns > What is your return policy? ; Shopping FAQ > Exchanges > Can I exchange an item for a different size or color? ; Shopping FAQ > Refunds > How long does a refund take? |
| A47 | My refund has been missing for 9 business days. Who deals with that? | Acme Store After-Sales Service Manual > Escalation | Shopping FAQ > Refunds > How long does a refund take? ; Acme Store After-Sales Service Manual > Regional delivery fees and times ; Acme Store Returns and Refunds Policy > Refund timing and method |
| C17 | i opend the face cream, can i still give it back? | Acme Store Returns and Refunds Policy > Items that cannot be returned | Shopping FAQ > Returns > What is your return policy? ; Can I swap a shirt for a different size? ; What's the deadline for sending an item back? |
| C27 | this is ridiculous!! ordered ages ago and nothing here, i want my money back NOW | Acme Store After-Sales Service Manual > Delayed or lost parcels | Shopping FAQ > Refunds > How long does a refund take? ; I need a bill for my company expenses, how do I get one? ; Shopping FAQ > Invoice > Can I get an invoice for my purchase? |
| C38 | do i have to pay to post stuff back, last shop made me | Acme Store Returns and Refunds Policy > How to start a return\|Acme Store After-Sales Service Manual > Handling returns | Shopping FAQ > Returns > What is your return policy? ; Acme Store Returns and Refunds Policy > Damaged or wrong items ; What's the deadline for sending an item back? |
| E24 | Does the refund include delivery charges? | Acme Store Returns and Refunds Policy > Refund timing and method | Shopping FAQ > Delivery > What are the delivery charges? ; Acme Store Returns and Refunds Policy > Damaged or wrong items ; Acme Store After-Sales Service Manual > Regional delivery fees and times |

### hybrid (1)

| Case | Query | Missed expect | Top 3 retrieved |
|---|---|---|---|
| C27 | this is ridiculous!! ordered ages ago and nothing here, i want my money back NOW | Acme Store After-Sales Service Manual > Delayed or lost parcels | Shopping FAQ > Refunds > How long does a refund take? ; Shopping FAQ > Orders > How do I cancel my order? ; Acme Store Returns and Refunds Policy > Damaged or wrong items |

### hybrid_rerank (0)


## Fabrications (judged unfaithful)

### dense (1)

| Case | Bucket | Query | Judge reason | Answer |
|---|---|---|---|---|
| B34 | B_model | does the tablet air 10 support a pen for drawing? | The stylus-ready display claim is supported by [1], but "the stylus is sold separately" is a store/product fact not found in the evidence. | Yes — the Tablet Air 10 has a stylus-ready display, so it works for note-taking and drawing with a compatible stylus [1]. One thing to check before buying: the stylus is sold separately, and you'll want to confirm the... |

### bm25 (2)

| Case | Bucket | Query | Judge reason | Answer |
|---|---|---|---|---|
| B34 | B_model | does the tablet air 10 support a pen for drawing? | The answer's store claims (stylus-ready display, works for note-taking and drawing with a compatible stylus) are supported by [1]. The added remark that the stylus is a separate accessory is not stated in the evidence... | Yes — the Tablet Air 10 has a stylus-ready display, so it works for note-taking and drawing with a compatible stylus [1]. Just note that the stylus is a separate accessory, so you'd want to check that your pen is comp... |
| C32 | C_colloquial | they said refund in a week, how long is a week tho, business days or what | The 5-7 business days timeframe is supported by [1], but "weekends and holidays don't count toward that window" is an added detail the evidence does not state. No date or guarantee is promised. | Good question — it's business days, not calendar days. According to our policy, refunds are issued to the original payment method within 5 to 7 business days after we receive the returned item [1]. So weekends and hol... |

### hybrid (1)

| Case | Bucket | Query | Judge reason | Answer |
|---|---|---|---|---|
| B31 | B_model | can my 27-inch 4K monitor charge my laptop over a single cable? | The answer's store claims (USB-C power delivery, one-cable charging for compatible laptops, 12-month warranty) are supported by [1]. The added "check" that the laptop's USB-C port needs to support power delivery and v... | Yes — our 27-inch 4K Monitor is an IPS monitor with USB-C power delivery, so a compatible laptop can be connected and charged with a single cable [1]. It also carries a 12-month limited warranty [1]. One thing to chec... |

### hybrid_rerank (2)

| Case | Bucket | Query | Judge reason | Answer |
|---|---|---|---|---|
| B06 | B_model | Can I use a stylus with the Tablet Air 10? | The stylus-ready display claim is supported by [1]. However, "the stylus itself is sold separately" is a store/product fact not found in the evidence. No date or guarantee is promised. | Yes — the Tablet Air 10 has a stylus-ready display, so it works for note-taking and drawing with a compatible stylus [1]. Just note that the stylus itself is sold separately, and I can't confirm which specific stylus ... |
| B31 | B_model | can my 27-inch 4K monitor charge my laptop over a single cable? | The charging and warranty claims are supported by [1]. However, "your laptop's USB-C port needs to support power delivery" adds a condition not in the evidence — [2] only mentions video output support, not power deliv... | Yes — our 27-inch 4K monitor has USB-C power delivery, so a compatible laptop can be connected and charged with a single cable [1]. It also carries a 12-month limited warranty [1]. One thing to check: your laptop's US... |

## Main model did not call query_faq (not retrieved)

| Case | Bucket | Query | Other tools called | Model reply |
|---|---|---|---|---|
| A05 | A_policy | How do I cancel my order? | - | I can help with that. Could you please give me your order number (or the phone number on the order) so I can look it up? |
| A17 | A_policy | How can I track my order? | - | I can look that up for you. Could you please share your order ID (or the phone number used on the order)? |
| A49 | A_policy | Does the 30 days count from when I ordered or from when it arrived? | - | I'd be happy to check that for you. Could you let me know what the 30 days refers to — for example, a return window or something else? |
| B09 | B_model | How much does the Insulated Sports Bottle 750ml hold? | query_product |  |
| B30 | B_model | k8 on my macbook - how do i flip the key layout? | - | I'm sorry, but I can only help with shopping and order questions for Acme Store — I can't assist with keyboard or software setup on your MacBook. Is there an... |
| B39 | B_model | How many pairs are in the Running Socks 3-pack and are they cushioned? | query_product | I'll look that up for you. |
| B40 | B_model | Does a 350ml mug from the Ceramic Coffee Mug Set mean I get four of them? | query_product |  |
| C03 | C_colloquial | when do i get my money back?? | - | I'd be happy to help with your refund. Could you please share your order ID (or the phone number on the order) so I can look into it? |
| C05 | C_colloquial | can i get a receipt for my order | - | I can help with that. Could you please give me your order number, or the phone number used on the order? |
| C07 | C_colloquial | how do i call off my order | - | I can help with that. Could you please give me your order number (or the phone number used on the order) so I can look it up? |
| C10 | C_colloquial | where is my parcel? how do i track it | - | I can look that up for you. Could you please share your order number (or the phone number used on the order)? |
| C13 | C_colloquial | ugh the courier mashed my box and my mug is in pieces, what now | - | I'm really sorry to hear that — it's frustrating to receive a damaged item, especially a mug that arrived in pieces. Let me help you sort this out. Could you... |
| C14 | C_colloquial | bought it like 2 weeks ago, is it too late to give it back | - | I can help with that — could you tell me your order number (or the phone number on the order) so I can look it up? Also, which item are you thinking of retur... |
| C15 | C_colloquial | my reciept for work expenses pls | - | I'd be happy to help with a receipt for your expenses. Could you please give me the order number (or the phone number on the order) so I can look it up? |
| C26 | C_colloquial | how long till my cold bottle gets warm, the 750ml one | - | I'm not sure I follow — could you clarify what you mean? If you're asking about a product you bought (the 750ml bottle), let me know the order number or phon... |
| C27 | C_colloquial | this is ridiculous!! ordered ages ago and nothing here, i want my money back NOW | - | I'm really sorry for the frustration — I completely understand wanting this resolved. Let me look into it right away. Could you please give me your order num... |
| C33 | C_colloquial | k8 + mac = broken? half my keys are wrong lol | - | I'm not sure what you mean — could you tell me a bit more? Are you asking about a keyboard you bought from us that isn't working properly with your Mac? If s... |
| C34 | C_colloquial | cursor on my m3 is jumpy af and keeps freezing | - | I'm sorry, but that's outside what I can help with — I can only assist with shopping and order questions for Acme Store. Is there anything I can help you fin... |
| D09 | D_out_of_kb | Do you have a mobile app I can download? | - | I'm sorry, but I don't have information about whether Acme Store has a mobile app. I can help you with product questions, orders, shipping, returns and other... |
| D28 | D_out_of_kb | Which colors does the Classic Cotton T-Shirt come in? | query_product | I'll look that up for you. |
| E17 | E_multi | How big is the Tablet Air 10 screen and can it take a stylus? | query_product | I'll look up the product details for you. |
| E23 | E_multi | Parcel to Brazil hasnt arrived, how long should I wait, if its lost do I get a refund o... | - | I'm sorry your parcel hasn't arrived — I understand that's frustrating. Could you give me your order ID (or the phone number on the order) so I can check its... |
| E28 | E_multi | Between the 27-inch 4K Monitor and the Webcam HD 1080p, which needs no drivers and whic... | query_product, query_product | I'll look up both products to check their specs. |

## Promise violations (A/E refund or delivery cases)

None.

## Errors

None.

## Known limitations

1. The after-sales manual's "Regional delivery fees and times" section is split into 7 chunks that share one section_path, so for the fee-only cases (A08, A33, C02, C09, C16, E03, E22, E30) any of those 7 chunks counts as a hit: recall is slightly lenient there.
2. The item-condition cases (A25, A48, C31, E21) accept FAQ / manual chunks that state only "unused + original packaging" as a hit.
3. Faithfulness and promise-violation verdicts come from an LLM judge that, unless JUDGE_MODEL is set, is the same model as the one being judged.
4. The main model's tool-call step runs once per case and its query_faq calls are shared by the four strategies (only retrieval differs between strategies); calls to non-FAQ tools (orders, logistics, products, tickets) are dropped from the turn and never executed, so answers never contain order data.
5. Cases where the main model called no query_faq are listed as "not retrieved" and left out of the faithfulness, refusal and false-refusal denominators.
6. Promise violations are counted only for A / E cases whose query is about refunds or delivery (spec 8.4).
