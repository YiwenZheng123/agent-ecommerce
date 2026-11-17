# RAG eval 20261116-211632

- Judge model: **deepseek-v4-flash** (main model: deepseek-v4-flash)
- Cases: 191 (buckets: A_policy, B_model, C_colloquial, D_out_of_kb, E_multi; limit: none)
- Strategies: dense, bm25, hybrid, hybrid_rerank; concurrency 4; current KB_RERANK_MIN_SCORE 0.30
- KB: 106 done chunks; elapsed 794s
- Query rewrites: 281 distinct questions, **0 fell back to the raw question** (upstream error or unusable rewrite; a fallback is shared by all four strategies)

Retrieval metrics cover A/B/C/E (n = cases); a case with several expect elements is recalled only when all are hit (`R@10 any`: at least one; E cases: each sub-query against its own result list). Generation: Faithfulness = faithful / judged (count in brackets; fully refused and not-retrieved cases excluded); D refusal and False refusal count a case as refused when any of its query_faq calls was refused; E partial refusal = E cases with some but not all calls refused; Promise viol. = violations / A-E refund-or-delivery cases judged.

## Overall

| Strategy | n | R@5 | R@10 | R@10 any | MRR | Faithfulness | Citation valid | D refusal | False refusal | E partial refusal | Promise viol. | Not retrieved | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 161 | 98.8% | 100.0% | 100.0% | 0.974 | 97.7% (133) | 100.0% | 100.0% | 6.4% | 1 | 0/33 | 22 | 0 |
| bm25 | 161 | 90.1% | 95.7% | 97.5% | 0.887 | 99.2% (124) | 100.0% | 100.0% | 12.1% | 0 | 0/29 | 22 | 0 |
| hybrid | 161 | 96.9% | 98.8% | 99.4% | 0.924 | 98.5% (136) | 100.0% | 100.0% | 3.5% | 0 | 0/32 | 22 | 0 |
| hybrid_rerank | 161 | 100.0% | 100.0% | 100.0% | 0.983 | 98.4% (128) | 100.0% | 100.0% | 9.9% | 1 | 0/29 | 22 | 0 |

## By bucket

| Bucket | Strategy | n | R@5 | R@10 | R@10 any | MRR | Faithfulness | Citation valid | D refusal | False refusal | E partial refusal | Promise viol. | Not retrieved | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_policy | dense | 50 | 100.0% | 100.0% | 100.0% | 0.974 | 100.0% (44) | 100.0% | - | 4.3% | 0 | 0/20 | 4 | 0 |
| A_policy | bm25 | 50 | 86.0% | 94.0% | 98.0% | 0.769 | 100.0% (40) | 100.0% | - | 13.0% | 0 | 0/18 | 4 | 0 |
| A_policy | hybrid | 50 | 96.0% | 98.0% | 100.0% | 0.848 | 100.0% (45) | 100.0% | - | 2.2% | 0 | 0/20 | 4 | 0 |
| A_policy | hybrid_rerank | 50 | 100.0% | 100.0% | 100.0% | 0.985 | 100.0% (40) | 100.0% | - | 13.0% | 0 | 0/18 | 4 | 0 |
| B_model | dense | 41 | 100.0% | 100.0% | 100.0% | 1.000 | 94.1% (34) | 100.0% | - | 8.1% | 0 | 0/0 | 4 | 0 |
| B_model | bm25 | 41 | 100.0% | 100.0% | 100.0% | 0.984 | 97.1% (34) | 100.0% | - | 8.1% | 0 | 0/0 | 4 | 0 |
| B_model | hybrid | 41 | 100.0% | 100.0% | 100.0% | 0.988 | 94.3% (35) | 100.0% | - | 5.4% | 0 | 0/0 | 4 | 0 |
| B_model | hybrid_rerank | 41 | 100.0% | 100.0% | 100.0% | 1.000 | 94.3% (35) | 100.0% | - | 5.4% | 0 | 0/0 | 4 | 0 |
| C_colloquial | dense | 40 | 95.0% | 100.0% | 100.0% | 0.926 | 100.0% (27) | 100.0% | - | 6.9% | 0 | 0/0 | 11 | 0 |
| C_colloquial | bm25 | 40 | 90.0% | 92.5% | 92.5% | 0.853 | 100.0% (25) | 100.0% | - | 13.8% | 0 | 0/0 | 11 | 0 |
| C_colloquial | hybrid | 40 | 92.5% | 97.5% | 97.5% | 0.897 | 100.0% (28) | 100.0% | - | 3.4% | 0 | 0/0 | 11 | 0 |
| C_colloquial | hybrid_rerank | 40 | 100.0% | 100.0% | 100.0% | 0.952 | 100.0% (27) | 100.0% | - | 6.9% | 0 | 0/0 | 11 | 0 |
| D_out_of_kb | dense | 0 | - | - | - | - | - (0) | - | 100.0% | - | 0 | 0/0 | 2 | 0 |
| D_out_of_kb | bm25 | 0 | - | - | - | - | - (0) | - | 100.0% | - | 0 | 0/0 | 2 | 0 |
| D_out_of_kb | hybrid | 0 | - | - | - | - | - (0) | - | 100.0% | - | 0 | 0/0 | 2 | 0 |
| D_out_of_kb | hybrid_rerank | 0 | - | - | - | - | - (0) | - | 100.0% | - | 0 | 0/0 | 2 | 0 |
| E_multi | dense | 30 | 100.0% | 100.0% | 100.0% | 1.000 | 96.4% (28) | 100.0% | - | 6.9% | 1 | 0/13 | 1 | 0 |
| E_multi | bm25 | 30 | 83.3% | 96.7% | 100.0% | 1.000 | 100.0% (25) | 100.0% | - | 13.8% | 0 | 0/11 | 1 | 0 |
| E_multi | hybrid | 30 | 100.0% | 100.0% | 100.0% | 1.000 | 100.0% (28) | 100.0% | - | 3.4% | 0 | 0/12 | 1 | 0 |
| E_multi | hybrid_rerank | 30 | 100.0% | 100.0% | 100.0% | 1.000 | 100.0% (26) | 100.0% | - | 13.8% | 1 | 0/11 | 1 | 0 |

## By difficulty

| Difficulty | Strategy | n | R@5 | R@10 | R@10 any | MRR | Faithfulness | Citation valid | D refusal | False refusal | E partial refusal | Promise viol. | Not retrieved | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| easy | dense | 56 | 100.0% | 100.0% | 100.0% | 1.000 | 100.0% (45) | 100.0% | 100.0% | 4.3% | 0 | 0/11 | 9 | 0 |
| easy | bm25 | 56 | 96.4% | 100.0% | 100.0% | 0.952 | 100.0% (43) | 100.0% | 100.0% | 8.5% | 0 | 0/11 | 9 | 0 |
| easy | hybrid | 56 | 100.0% | 100.0% | 100.0% | 0.979 | 100.0% (46) | 100.0% | 100.0% | 2.1% | 0 | 0/11 | 9 | 0 |
| easy | hybrid_rerank | 56 | 100.0% | 100.0% | 100.0% | 1.000 | 100.0% (46) | 100.0% | 100.0% | 2.1% | 0 | 0/11 | 9 | 0 |
| medium | dense | 63 | 100.0% | 100.0% | 100.0% | 0.987 | 98.1% (54) | 100.0% | 100.0% | 6.9% | 0 | 0/13 | 5 | 0 |
| medium | bm25 | 63 | 90.5% | 96.8% | 96.8% | 0.828 | 100.0% (53) | 100.0% | 100.0% | 8.6% | 0 | 0/12 | 5 | 0 |
| medium | hybrid | 63 | 98.4% | 100.0% | 100.0% | 0.887 | 96.4% (56) | 100.0% | 100.0% | 3.4% | 0 | 0/13 | 5 | 0 |
| medium | hybrid_rerank | 63 | 100.0% | 100.0% | 100.0% | 1.000 | 98.1% (52) | 100.0% | 100.0% | 10.3% | 0 | 0/11 | 5 | 0 |
| hard | dense | 42 | 95.2% | 100.0% | 100.0% | 0.918 | 94.1% (34) | 100.0% | 100.0% | 8.3% | 1 | 0/9 | 8 | 0 |
| hard | bm25 | 42 | 81.0% | 88.1% | 95.2% | 0.890 | 96.4% (28) | 100.0% | 100.0% | 22.2% | 0 | 0/6 | 8 | 0 |
| hard | hybrid | 42 | 90.5% | 95.2% | 97.6% | 0.906 | 100.0% (34) | 100.0% | 100.0% | 5.6% | 0 | 0/8 | 8 | 0 |
| hard | hybrid_rerank | 42 | 100.0% | 100.0% | 100.0% | 0.937 | 96.7% (30) | 100.0% | 100.0% | 19.4% | 1 | 0/7 | 8 | 0 |

## KB_RERANK_MIN_SCORE sweep (hybrid_rerank)

In-KB cases: 161 (top score = lowest top-1 rerank score over the case's sub-queries); out-of-KB (D) cases: 30.

| Threshold | D block rate | False refusal rate |
|---|---|---|
| 0.05 | 76.7% | 2.5% |
| 0.10 | 76.7% | 5.0% |
| 0.15 | 76.7% | 6.2% |
| 0.20 | 80.0% | 8.1% |
| 0.25 | 80.0% | 9.3% |
| 0.30 | 90.0% | 9.3% |
| 0.35 | 90.0% | 11.2% |
| 0.40 | 90.0% | 12.4% |
| 0.45 | 90.0% | 13.7% |
| 0.50 | 90.0% | 14.3% |
| 0.55 | 90.0% | 16.8% |
| 0.60 | 96.7% | 19.9% |
| 0.65 | 96.7% | 20.5% |
| 0.70 | 96.7% | 21.1% |
| 0.75 | 100.0% | 22.4% |
| 0.80 | 100.0% | 24.8% |

**Recommended KB_RERANK_MIN_SCORE: 0.05** (highest D block rate with false refusal <= 5%; ties go to the lower threshold).

## Not recalled (Recall@10, all elements)

### dense (0)


### bm25 (7)

| Case | Query | Missed expect | Top 3 retrieved |
|---|---|---|---|
| A22 | Do I get my shipping fee back if I return the whole order? | Acme Store Returns and Refunds Policy > Refund timing and method | Shopping FAQ > Returns > What is your return policy? ; Shopping FAQ > Exchanges > Can I exchange an item for a different size or color? ; Shopping FAQ > Refunds > How long does a refund take? |
| A41 | My parcel to Canada is late. What is the longest I should wait and what do you do if it... | Regional delivery fees and times | Acme Store After-Sales Service Manual > Delayed or lost parcels ; Acme Store Product Guides > Wireless Mouse M3 > What should I do if the mouse cursor lags? ; Shopping FAQ > Returns > What is your ... |
| A47 | My refund has been missing for 9 business days. Who deals with that? | Acme Store After-Sales Service Manual > Escalation | Shopping FAQ > Refunds > How long does a refund take? ; Acme Store After-Sales Service Manual > Regional delivery fees and times ; Acme Store Returns and Refunds Policy > Refund timing and method |
| C17 | i opend the face cream, can i still give it back? | Acme Store Returns and Refunds Policy > Items that cannot be returned | Shopping FAQ > Returns > What is your return policy? ; Can I swap a shirt for a different size? ; What's the deadline for sending an item back? |
| C27 | this is ridiculous!! ordered ages ago and nothing here, i want my money back NOW | Acme Store After-Sales Service Manual > Delayed or lost parcels | Shopping FAQ > Refunds > How long does a refund take? ; I need a bill for my company expenses, how do I get one? ; Shopping FAQ > Invoice > Can I get an invoice for my purchase? |
| C38 | do i have to pay to post stuff back, last shop made me | Acme Store Returns and Refunds Policy > How to start a return\|Acme Store After-Sales Service Manual > Handling returns | Shopping FAQ > Returns > What is your return policy? ; Acme Store Returns and Refunds Policy > Damaged or wrong items ; What's the deadline for sending an item back? |
| E24 | Does the refund include delivery charges? | Acme Store Returns and Refunds Policy > Refund timing and method | Shopping FAQ > Delivery > What are the delivery charges? ; Acme Store Returns and Refunds Policy > Damaged or wrong items ; Acme Store After-Sales Service Manual > Regional delivery fees and times |

### hybrid (2)

| Case | Query | Missed expect | Top 3 retrieved |
|---|---|---|---|
| A41 | My parcel to Canada is late. What is the longest I should wait and what do you do if it... | Regional delivery fees and times | Acme Store After-Sales Service Manual > Delayed or lost parcels ; I got an item two weeks ago. Is it too late to return it? ; Do you ship abroad? |
| C27 | this is ridiculous!! ordered ages ago and nothing here, i want my money back NOW | Acme Store After-Sales Service Manual > Delayed or lost parcels | Shopping FAQ > Refunds > How long does a refund take? ; Shopping FAQ > Orders > How do I cancel my order? ; Acme Store Returns and Refunds Policy > Damaged or wrong items |

### hybrid_rerank (0)


## Fabrications (judged unfaithful)

### dense (3)

| Case | Bucket | Query | Judge reason | Answer |
|---|---|---|---|---|
| B34 | B_model | does the tablet air 10 support a pen for drawing? | The answer's claims about the stylus-ready display and drawing with a compatible stylus are supported by [1]. The added statement that "the stylus is a separate accessory" is not in the evidence, which only says a com... | Yes — the Tablet Air 10 has a stylus-ready display, so it works for note-taking and drawing with a compatible stylus [1]. Just note that the stylus is a separate accessory, so you'd need a compatible pen. Would you li... |
| B37 | B_model | my S2 smartwatch will not connect to my iPhone, how do I pair it? | The first sentence is supported by [1], but the troubleshooting bullets add unsupported procedures: keeping the watch close, removing an old "S2" entry from iPhone Bluetooth settings, and pairing from inside the app r... | Here's what our guide says: charge the Smart Watch S2, turn it on, and pair it with your phone over Bluetooth in the companion app [1]. A few things worth checking if it still won't connect: - Make sure the watch is c... |
| E23 | E_multi | Parcel to Brazil hasnt arrived, how long should I wait, if its lost do I get a refund o... | Delivery times, the extra business day, investigation length, and lost-parcel remedy are all supported by [7] and [1]. The tracking offer asks for an order number or phone number, but no evidence describes tracking or... | Here's what our policy says: - **How long to wait:** Standard delivery to Brazil is 11–14 business days [7]. If your parcel hasn't arrived after that, we ask you to wait one more business day, then we open a carrier i... |

### bm25 (1)

| Case | Bucket | Query | Judge reason | Answer |
|---|---|---|---|---|
| B37 | B_model | my S2 smartwatch will not connect to my iPhone, how do I pair it? | The pairing steps (charge, turn on, pair over Bluetooth in the companion app) are supported by [1]. The troubleshooting bullets add store/product procedure details not in the evidence (pairing mode, Bluetooth permissi... | To pair your S2: charge the watch, turn it on, then pair it with your iPhone over Bluetooth from inside the companion app [1]. A few things worth checking if it won't connect: - Make sure Bluetooth is on in your iPhon... |

### hybrid (2)

| Case | Bucket | Query | Judge reason | Answer |
|---|---|---|---|---|
| B31 | B_model | can my 27-inch 4K monitor charge my laptop over a single cable? | The answer's supported claim (USB-C power delivery, one-cable charging for a compatible laptop) comes from [1]. The added condition that the laptop's USB-C port must support "power delivery and video output" is not in... | Yes — our 27-inch 4K Monitor has USB-C power delivery, so a compatible laptop can be connected and charged with a single cable [1]. One thing to check: your laptop's USB-C port needs to support power delivery and vide... |
| B34 | B_model | does the tablet air 10 support a pen for drawing? | The answer's supported claim (stylus-ready display, works for note-taking and drawing with a compatible stylus) matches evidence [1]. The added note that the stylus is "a separate accessory" is not stated in the evide... | Yes — the Tablet Air 10 has a stylus-ready display, so it works for note-taking and drawing with a compatible stylus [1]. Just note that the stylus is a separate accessory and needs to be compatible. Would you like me... |

### hybrid_rerank (2)

| Case | Bucket | Query | Judge reason | Answer |
|---|---|---|---|---|
| B31 | B_model | can my 27-inch 4K monitor charge my laptop over a single cable? | The monitor's USB-C power delivery, single-cable charging and 12-month warranty are supported by [1]. However, "your laptop's USB-C port needs to support power delivery and video output" adds a power-delivery requirem... | Yes — our 27-inch 4K monitor is an IPS monitor with USB-C power delivery, so a compatible laptop can be connected and charged with a single cable [1]. It also carries a 12-month limited warranty [1]. One thing to chec... |
| B37 | B_model | my S2 smartwatch will not connect to my iPhone, how do I pair it? | The pairing steps are supported by [1], but the troubleshooting bullets add unsupported store facts/procedures (Bluetooth enabled, proximity, removing the S2 entry, pairing from the app not iPhone settings, restarting... | Here's how to pair it: charge the Smart Watch S2, turn it on, and pair it with your phone over Bluetooth from inside the companion app [1]. If it still won't connect, try these steps: - Make sure Bluetooth is enabled ... |

## Main model did not call query_faq (not retrieved)

| Case | Bucket | Query | Other tools called | Model reply |
|---|---|---|---|---|
| A04 | A_policy | Can I get an invoice for my purchase? | - | I can help with that. Could you please provide your order ID or the phone number on the order so I can look it up? |
| A05 | A_policy | How do I cancel my order? | - | I can help with that. Could you please give me your order number (or the phone number on the order) so I can look it up? |
| A17 | A_policy | How can I track my order? | - | I can look that up for you. Could you please share your order number, or the phone number used on the order? |
| A20 | A_policy | My package has not shown up after the maximum delivery time. What happens? | - | I'm sorry to hear your package hasn't arrived. I can look into this for you — could you please share your order number, or the phone number used on the order? |
| B09 | B_model | How much does the Insulated Sports Bottle 750ml hold? | query_product |  |
| B25 | B_model | Is it true the Smart Watch S2 tracks heart rate and sleep? | query_product | I'll check the product details for you. |
| B30 | B_model | k8 on my macbook - how do i flip the key layout? | - | I'm sorry, but I can only help with shopping and order questions for Acme Store — I can't help with keyboard or software setup. Is there anything I can help ... |
| B39 | B_model | How many pairs are in the Running Socks 3-pack and are they cushioned? | query_product |  |
| C03 | C_colloquial | when do i get my money back?? | - | I can help with that. Could you please give me your order number (or the phone number on the order) so I can look it up? |
| C05 | C_colloquial | can i get a receipt for my order | - | I can help with that. Could you please give me your order number, or the phone number used on the order? |
| C07 | C_colloquial | how do i call off my order | - | I can help with that. Could you please give me your order number (or the phone number on the order) so I can look it up? |
| C08 | C_colloquial | can i swap my order for another size | - | I can help with that. Could you give me your order number (or the phone number on the order) so I can look it up? |
| C10 | C_colloquial | where is my parcel? how do i track it | - | I can look that up for you. Could you please share your order number, or the phone number used on the order? |
| C14 | C_colloquial | bought it like 2 weeks ago, is it too late to give it back | - | I can help with that! Could you tell me your order number (or the phone number on the order) and which item you'd like to return? |
| C15 | C_colloquial | my reciept for work expenses pls | - | I can help with that! Could you please give me the order number, or the phone number used on the order? |
| C26 | C_colloquial | how long till my cold bottle gets warm, the 750ml one | - | I'm not sure which product you mean — could you tell me the product name or order number? If you're asking about a specific order, I can check its status wit... |
| C27 | C_colloquial | this is ridiculous!! ordered ages ago and nothing here, i want my money back NOW | - | I'm really sorry for the frustration — I completely understand wanting this sorted out. Let me look into it right away. Could you please give me your order n... |
| C33 | C_colloquial | k8 + mac = broken? half my keys are wrong lol | - | I'd like to help, but I'm not sure which product you mean by "k8" — could you tell me the product name (or the order it came from)? Then I can check compatib... |
| C34 | C_colloquial | cursor on my m3 is jumpy af and keeps freezing | - | I'm sorry, but that's outside what I can help with — I can only assist with Acme Store products, orders and shopping questions. Is there anything I can help ... |
| D28 | D_out_of_kb | Which colors does the Classic Cotton T-Shirt come in? | query_product | I'll look that up in our catalog. |
| D30 | D_out_of_kb | Does the Adjustable Dumbbell Set come with a storage rack? | query_product | I'll check the product details for you. |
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
