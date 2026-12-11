# Qualitative Error & Ambiguity Analysis

- **Test queries analyzed:** 100
- **Teacher vs. Soft-KL disagreements:** 3 (3.0%)
- **Ambiguous queries (teacher top-1 < 0.70):** 14 (14.0%)

## Selected Sample Comparisons

### 1. `cheaper alternative to samsung t7 portable ssd to buy` (`q_0675` — Disagreement)
- **Teacher (transactional):** `trans=0.58, infor=0.08, compa=0.31, navig=0.01, suppo=0.02`
- **Soft-KL (comparison, JSD=0.1380):** `trans=0.40, infor=0.10, compa=0.48, navig=0.01, suppo=0.01`
- **Hard-CE (transactional, JSD=0.3873):** `trans=0.98, infor=0.00, compa=0.00, navig=0.01, suppo=0.00`
- **Teacher Reasoning:** The user wants to buy an alternative product while implicitly comparing specs against a named model.

### 2. `hydro flask 32oz bottle replacement parts` (`q_0530` — Disagreement)
- **Teacher (transactional):** `trans=0.75, infor=0.08, compa=0.02, navig=0.02, suppo=0.13`
- **Soft-KL (support, JSD=0.4312):** `trans=0.17, infor=0.27, compa=0.02, navig=0.05, suppo=0.48`
- **Hard-CE (transactional, JSD=0.0786):** `trans=0.75, infor=0.04, compa=0.01, navig=0.01, suppo=0.18`
- **Teacher Reasoning:** The user is looking to buy replacement parts for an existing product.

### 3. `new balance gift card balance` (`q_0329` — Disagreement)
- **Teacher (navigational):** `trans=0.05, infor=0.05, compa=0.01, navig=0.72, suppo=0.17`
- **Soft-KL (support, JSD=0.2824):** `trans=0.03, infor=0.04, compa=0.01, navig=0.38, suppo=0.54`
- **Hard-CE (support, JSD=0.3378):** `trans=0.01, infor=0.02, compa=0.01, navig=0.34, suppo=0.62`
- **Teacher Reasoning:** The user wants to check their gift card balance, which is an account-related navigational task.

### 4. `garmin forerunner 265 repair center` (`q_0216` — Ambiguous)
- **Teacher (support):** `trans=0.02, infor=0.05, compa=0.01, navig=0.45, suppo=0.47`
- **Soft-KL (support, JSD=0.0541):** `trans=0.03, infor=0.04, compa=0.01, navig=0.39, suppo=0.54`
- **Hard-CE (support, JSD=0.3613):** `trans=0.01, infor=0.01, compa=0.01, navig=0.06, suppo=0.91`
- **Teacher Reasoning:** The user is looking for a repair or service center location for a device.

### 5. `anker gift card balance` (`q_0948` — Ambiguous)
- **Teacher (support):** `trans=0.04, infor=0.03, compa=0.01, navig=0.42, suppo=0.50`
- **Soft-KL (support, JSD=0.0472):** `trans=0.02, infor=0.04, compa=0.01, navig=0.46, suppo=0.48`
- **Hard-CE (support, JSD=0.0989):** `trans=0.01, infor=0.02, compa=0.01, navig=0.36, suppo=0.61`
- **Teacher Reasoning:** The user is trying to check their Anker gift card balance.

### 6. `alternatives to levi 501 jeans under 1000` (`q_0886` — Ambiguous)
- **Teacher (transactional):** `trans=0.55, infor=0.05, compa=0.36, navig=0.02, suppo=0.02`
- **Soft-KL (transactional, JSD=0.1533):** `trans=0.75, infor=0.05, compa=0.18, navig=0.01, suppo=0.01`
- **Hard-CE (transactional, JSD=0.4041):** `trans=0.98, infor=0.00, compa=0.00, navig=0.00, suppo=0.00`
- **Teacher Reasoning:** The user wants to buy affordable alternatives to a specific jeans model.

### 7. `should i buy kitchenaid stand mixer or wait for sale` (`q_0616` — Ambiguous)
- **Teacher (transactional):** `trans=0.55, infor=0.15, compa=0.27, navig=0.01, suppo=0.02`
- **Soft-KL (transactional, JSD=0.2341):** `trans=0.79, infor=0.12, compa=0.05, navig=0.02, suppo=0.02`
- **Hard-CE (transactional, JSD=0.3628):** `trans=0.94, infor=0.02, compa=0.01, navig=0.01, suppo=0.02`
- **Teacher Reasoning:** The user is deciding whether to buy a kitchen appliance now or wait for a deal, balancing buying intent with timing.

### 8. `top rated electric toothbrush what should i get` (`q_0165` — Ambiguous)
- **Teacher (transactional):** `trans=0.55, infor=0.38, compa=0.05, navig=0.01, suppo=0.01`
- **Soft-KL (transactional, JSD=0.0500):** `trans=0.50, infor=0.39, compa=0.08, navig=0.01, suppo=0.01`
- **Hard-CE (informational, JSD=0.3413):** `trans=0.13, infor=0.82, compa=0.02, navig=0.01, suppo=0.02`
- **Teacher Reasoning:** The user is looking for recommendations on top rated electric toothbrushes to buy.

### 9. `alternatives to cerave moisturizing cream under 3000` (`q_0343` — Ambiguous)
- **Teacher (transactional):** `trans=0.58, infor=0.07, compa=0.32, navig=0.01, suppo=0.02`
- **Soft-KL (transactional, JSD=0.1290):** `trans=0.75, infor=0.04, compa=0.19, navig=0.01, suppo=0.01`
- **Hard-CE (transactional, JSD=0.3870):** `trans=0.98, infor=0.00, compa=0.00, navig=0.00, suppo=0.00`
- **Teacher Reasoning:** The user wants to purchase affordable alternative moisturizing creams while comparing them against Cerave.

### 10. `best noise cancelling headphones for travel under 50` (`q_0299` — High-Confidence Match)
- **Teacher (transactional):** `trans=0.88, infor=0.03, compa=0.06, navig=0.01, suppo=0.02`
- **Soft-KL (transactional, JSD=0.0611):** `trans=0.90, infor=0.04, compa=0.03, navig=0.01, suppo=0.01`
- **Hard-CE (transactional, JSD=0.1577):** `trans=0.98, infor=0.01, compa=0.00, navig=0.00, suppo=0.00`
- **Teacher Reasoning:** The user is looking to buy travel headphones under a specific price constraint.

### 11. `shop kitchenaid blender for smoothies under 50` (`q_0990` — High-Confidence Match)
- **Teacher (transactional):** `trans=0.92, infor=0.02, compa=0.03, navig=0.01, suppo=0.02`
- **Soft-KL (transactional, JSD=0.0397):** `trans=0.92, infor=0.03, compa=0.03, navig=0.02, suppo=0.01`
- **Hard-CE (transactional, JSD=0.1158):** `trans=0.98, infor=0.00, compa=0.00, navig=0.00, suppo=0.00`
- **Teacher Reasoning:** The user has a clear intent to buy a blender meeting specific functional and budgetary requirements.

### 12. `brooks ghost 16 vs asics gel kayano pros and cons` (`q_0400` — High-Confidence Match)
- **Teacher (comparison):** `trans=0.15, infor=0.10, compa=0.72, navig=0.01, suppo=0.02`
- **Soft-KL (comparison, JSD=0.1426):** `trans=0.04, infor=0.08, compa=0.85, navig=0.01, suppo=0.01`
- **Hard-CE (comparison, JSD=0.2841):** `trans=0.00, infor=0.01, compa=0.98, navig=0.00, suppo=0.00`
- **Teacher Reasoning:** The user is explicitly looking at the pros and cons comparing two running shoe models.

### 13. `what to look for when buying wireless earbuds` (`q_0293` — High-Confidence Match)
- **Teacher (informational):** `trans=0.05, infor=0.88, compa=0.04, navig=0.01, suppo=0.02`
- **Soft-KL (informational, JSD=0.0747):** `trans=0.03, infor=0.93, compa=0.01, navig=0.01, suppo=0.02`
- **Hard-CE (informational, JSD=0.1321):** `trans=0.01, infor=0.97, compa=0.01, navig=0.01, suppo=0.01`
- **Teacher Reasoning:** The user is seeking general buying advice and information prior to a purchase.

### 14. `difference between patagonia nano puff jacket and brooks ghost 16` (`q_0959` — High-Confidence Match)
- **Teacher (comparison):** `trans=0.02, infor=0.05, compa=0.90, navig=0.02, suppo=0.01`
- **Soft-KL (comparison, JSD=0.0945):** `trans=0.05, infor=0.10, compa=0.82, navig=0.01, suppo=0.01`
- **Hard-CE (comparison, JSD=0.1055):** `trans=0.01, infor=0.02, compa=0.97, navig=0.00, suppo=0.01`
- **Teacher Reasoning:** The user is comparing two entirely different products from different categories.

### 15. `rei package marked delivered not received` (`q_0252` — High-Confidence Match)
- **Teacher (support):** `trans=0.01, infor=0.04, compa=0.01, navig=0.14, suppo=0.80`
- **Soft-KL (support, JSD=0.0387):** `trans=0.01, infor=0.05, compa=0.01, navig=0.11, suppo=0.83`
- **Hard-CE (support, JSD=0.1780):** `trans=0.01, infor=0.01, compa=0.01, navig=0.02, suppo=0.95`
- **Teacher Reasoning:** The user is seeking assistance regarding a missing delivery from REI, indicating a post-purchase support issue.
