# Custom Chatbot Latency & Response Benchmark Report

- **Bot ID**: `bot_fs0rz2ri`
- **Business Name**: **Tata Moters**
- **Persona Name**: NxtDrive
- **Benchmark Session**: `bench_sess_aae43b17`
- **Timestamp**: `2026-12-05 17:14:13`
- **LangSmith Project**: `DocuVortex-Prod`

---

## 1. Latency & Throughput Benchmark Summary

| Turn / Scenario | TTFT (ms) | RAG (ms) | Emb (ms) | Qdrant (ms) | LLM (ms) | DB Crit (ms) | Total (ms) | Tokens | Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Turn 1: Cold Start / Overview** | 10662.1 ms | 7472.9 ms | 894.6 ms | 1148.3 ms | 3429.8 ms | 95.3 ms | 10998.8 ms | 200 | 578.7 tok/s |
| **Turn 2: Brochure / Technical Lookup** | 1520.8 ms | 814.6 ms | 499.4 ms | 296.8 ms | 1101.0 ms | 97.0 ms | 2013.4 ms | 431 | 867.6 tok/s |
| **Turn 3: Lead Capture & Booking** | 987.2 ms | 0.0 ms | 0.0 ms | 0.0 ms | 724.9 ms | 464.4 ms | 1190.0 ms | 100 | 471.8 tok/s |
| **Turn 4: Multi-turn Context Follow-up** | 761.9 ms | 0.0 ms | 0.0 ms | 0.0 ms | 741.3 ms | 229.4 ms | 971.2 ms | 105 | 480.4 tok/s |
| **AVERAGE** | **3483.0 ms** | **2071.9 ms** | **348.5 ms** | **361.3 ms** | **1499.2 ms** | **221.5 ms** | **3793.3 ms** | **209.0** | **599.6 tok/s** |

---

## 2. Turn-by-Turn User Queries, Full Responses & Latency Breakdown

### Turn 1: Cold Start / Overview (`trace=4f14e1f715`, `cold=1`)
- **User Query**: `Hello! What products, services, and pricing models do you offer?`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `10662.1 ms` (Client: `10809.7 ms`, LLM TTFT: `3188.3 ms`)
  - **Total Latency**: `10998.8 ms` (Client: `11155.3 ms`)
  - **Brochure RAG**: `7472.9 ms` (Emb: `894.6 ms`, Qdrant: `1148.3 ms`, Intent: `BROCHURE_RAG`)
  - **LLM Generation**: `3429.8 ms`
  - **Database Critical Path**: `95.3 ms` (Component sum: `6973.5 ms`)
  - **History Fetch**: `3439.2 ms`
  - **Tokens Generated**: `200` tokens (578.7 tok/s)

#### 🤖 Bot Response:

- **Product range**: Tata cars across SUVs, hatchbacks, and sedans, available for online purchase through the Tata.CARS digital showroom.  
- **Customer‑centric services**:  
  - Flexible test‑drive booking (hourly, daily, weekend).  
  - Service booking and cost estimation via the official service portal.  
  - Dealer locator for on‑road quotes, stock checks, and local offers.  
  - NeuPass rewards for eligible owners and 24/7 roadside assistance (18002098282).  
- **Pricing model**: Prices are model‑specific and vary by city, configuration, and applicable offers. Exact on‑road prices, RTO/insurance, and financing details are provided by authorized dealers or through the Tata.CARS support portal.  
- **Next step**: If you’re ready to explore a model or book a test drive, let me know your city and preferred vehicle type, and I’ll set it up for you.

---

### Turn 2: Brochure / Technical Lookup (`trace=bbb0606281`, `cold=0`)
- **User Query**: `Can you check your technical brochures and tell me the key specs and benefits?`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `1520.8 ms` (Client: `1522.1 ms`, LLM TTFT: `705.3 ms`)
  - **Total Latency**: `2013.4 ms` (Client: `2018.9 ms`)
  - **Brochure RAG**: `814.6 ms` (Emb: `499.4 ms`, Qdrant: `296.8 ms`, Intent: `BROCHURE_RAG`)
  - **LLM Generation**: `1101.0 ms`
  - **Database Critical Path**: `97.0 ms` (Component sum: `359.6 ms`)
  - **History Fetch**: `146.2 ms`
  - **Tokens Generated**: `431` tokens (867.6 tok/s)

#### 🤖 Bot Response:

Here are the headline technical specs for the Tata Safari’s three power‑train options, along with the everyday driving benefits they bring:

| Power‑train | Engine | Max Power | Max Torque | Key Benefit |
|-------------|--------|-----------|------------|-------------|
| **1.5 L NA Revotron** | 1498 cc, 4‑cyl, naturally aspirated | 106 PS @ 6000 rpm | 145 Nm @ 2100 rpm | Smooth, low‑RPM power for city cruising and easy hill‑climbing. |
| **1.5 L TGDi Hyperion** | 1498 cc, 4‑cyl, turbo‑charged | 160 PS @ 5000 rpm | 255 Nm @ 1750‑4000 rpm | Strong mid‑range torque for quick overtakes and spirited drives. |
| **1.5 L Kryojet Diesel** | 1497 cc, 4‑cyl, CRDi | 118 PS @ 4000 rpm | 260 Nm @ 1500‑2750 rpm (MT) / 280 Nm @ 1500‑2750 rpm (AT) | Excellent fuel efficiency and low‑end pull for long‑distance journeys. |

**Common benefits across all variants**

- **All‑terrain suspension** (Pure L, Adventure+ L, Accomplished, Accomplished+) for a comfortable ride on rough roads.  
- **R17–R19 alloy wheels** with 225 / 60 R18 or 225 / 55 R19 options, giving a good balance of grip and style.  
- **Independent front suspension** (lower wishbone + McPherson) and semi‑independent rear (twist‑beam) for stable handling.  
- **Front & rear disc brakes** for confident stopping power.  

If you’d like to dive deeper into a specific variant or compare them side‑by‑side, just let me know!

---

### Turn 3: Lead Capture & Booking (`trace=509f254f22`, `cold=0`)
- **User Query**: `I am interested in scheduling a consultation. My email is benchmark_user@example.com.`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `987.2 ms` (Client: `988.2 ms`, LLM TTFT: `618.5 ms`)
  - **Total Latency**: `1190.0 ms` (Client: `1200.2 ms`)
  - **Brochure RAG**: `0.0 ms` (Emb: `0.0 ms`, Qdrant: `0.0 ms`, Intent: `LEAD_SUBMISSION`)
  - **LLM Generation**: `724.9 ms`
  - **Database Critical Path**: `464.4 ms` (Component sum: `1034.5 ms`)
  - **History Fetch**: `285.7 ms`
  - **Tokens Generated**: `100` tokens (471.8 tok/s)

#### 🤖 Bot Response:

Sure thing! To set up a consultation, could you share:

1. Your full name  
2. Phone number (so we can reach you)  
3. City or area you’re located in  
4. Preferred Tata model or type (SUV, hatchback, sedan)  

Once I have that, I’ll forward your details to our team and you’ll receive a confirmation link to book your session. You can also visit our support page directly: https://tata.cars/support.html.

---

### Turn 4: Multi-turn Context Follow-up (`trace=329f6f91cc`, `cold=0`)
- **User Query**: `What was the email I gave you earlier and what are the next steps?`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `761.9 ms` (Client: `763.6 ms`, LLM TTFT: `633.6 ms`)
  - **Total Latency**: `971.2 ms` (Client: `982.2 ms`)
  - **Brochure RAG**: `0.0 ms` (Emb: `0.0 ms`, Qdrant: `0.0 ms`, Intent: `MEMORY_RECALL`)
  - **LLM Generation**: `741.3 ms`
  - **Database Critical Path**: `229.4 ms` (Component sum: `324.7 ms`)
  - **History Fetch**: `127.7 ms`
  - **Tokens Generated**: `105` tokens (480.4 tok/s)

#### 🤖 Bot Response:

I’ve noted the email you shared. To move forward with the consultation, please provide:

1. Your full name  
2. Phone number (so we can reach you)  
3. City or area you’re located in  
4. Preferred Tata model or type (SUV, hatchback, sedan)

Once we have those details, we’ll forward your request to the team and you’ll receive a confirmation link to book your session. You can also visit our support page directly: https://tata.cars/support.html.

---
