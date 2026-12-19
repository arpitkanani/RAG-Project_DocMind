# Custom Chatbot Latency & Response Benchmark Report

- **Bot ID**: `bot_fs0rz2ri`
- **Business Name**: **Tata Moters**
- **Persona Name**: NxtDrive
- **Benchmark Session**: `bench_sess_90a853a7`
- **Timestamp**: `2026-12-05 17:28:59`
- **LangSmith Project**: `DocuVortex-Prod`

---

## 1. Latency & Throughput Benchmark Summary

| Turn / Scenario | TTFT (ms) | RAG (ms) | Emb (ms) | Qdrant (ms) | LLM (ms) | DB Crit (ms) | Total (ms) | Tokens | Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Turn 1: Cold Start / Overview** | 10733.2 ms | 7682.4 ms | 1345.0 ms | 1166.8 ms | 3232.9 ms | 105.2 ms | 11021.4 ms | 194 | 654.2 tok/s |
| **Turn 2: Brochure / Technical Lookup** | 1180.5 ms | 559.8 ms | 317.2 ms | 227.3 ms | 1178.4 ms | 100.6 ms | 1839.4 ms | 544 | 813.5 tok/s |
| **Turn 3: Lead Capture & Booking** | 802.6 ms | 0.0 ms | 0.0 ms | 0.0 ms | 495.9 ms | 532.6 ms | 1029.5 ms | 98 | 417.3 tok/s |
| **Turn 4: Multi-turn Context Follow-up** | 734.3 ms | 0.0 ms | 0.0 ms | 0.0 ms | 704.0 ms | 244.0 ms | 948.5 ms | 113 | 520.6 tok/s |
| **AVERAGE** | **3362.7 ms** | **2060.5 ms** | **415.6 ms** | **348.5 ms** | **1402.8 ms** | **245.6 ms** | **3709.7 ms** | **237.2** | **601.4 tok/s** |

---

## 2. Turn-by-Turn User Queries, Full Responses & Latency Breakdown

### Turn 1: Cold Start / Overview (`trace=a52c3963e2`, `cold=1`)
- **User Query**: `Hello! What products, services, and pricing models do you offer?`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `10733.2 ms` (Client: `10887.5 ms`, LLM TTFT: `3049.8 ms`)
  - **Total Latency**: `11021.4 ms` (Client: `11184.1 ms`)
  - **Brochure RAG**: `7682.4 ms` (Emb: `1345.0 ms`, Qdrant: `1166.8 ms`, Intent: `BROCHURE_RAG`)
  - **LLM Generation**: `3232.9 ms`
  - **Database Critical Path**: `105.2 ms` (Component sum: `6895.4 ms`)
  - **History Fetch**: `3395.2 ms`
  - **Tokens Generated**: `194` tokens (654.2 tok/s)

#### 🤖 Bot Response:

We offer a full Tata Motors experience through the TATA.CARS platform:

- **Product range** – SUVs, hatchbacks and sedans from Tata’s latest lineup.  
- **Digital showroom & online buying** – browse models, compare features and place orders online.  
- **Test‑drive booking** – schedule a flexible test drive (hour, day or weekend).  
- **Service & maintenance** – book service appointments and get cost estimates.  
- **Dealer locator** – find an authorised dealer for on‑road quotes, stock and offers.  
- **NeuPass rewards** – earn and redeem points on eligible purchases.  
- **Roadside assistance** – 24/7 emergency support (18002098282).

**Pricing** – We don’t publish exact on‑road prices, insurance or EMI details here. For the most accurate pricing, discounts and financing options, please connect with an authorised dealer or use our online booking tool.

---

### Turn 2: Brochure / Technical Lookup (`trace=cb0fecd996`, `cold=0`)
- **User Query**: `Can you check your technical brochures and tell me the key specs and benefits?`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `1180.5 ms` (Client: `1182.3 ms`, LLM TTFT: `619.9 ms`)
  - **Total Latency**: `1839.4 ms` (Client: `1851.1 ms`)
  - **Brochure RAG**: `559.8 ms` (Emb: `317.2 ms`, Qdrant: `227.3 ms`, Intent: `BROCHURE_RAG`)
  - **LLM Generation**: `1178.4 ms`
  - **Database Critical Path**: `100.6 ms` (Component sum: `345.9 ms`)
  - **History Fetch**: `122.8 ms`
  - **Tokens Generated**: `544` tokens (813.5 tok/s)

#### 🤖 Bot Response:

Here are the key technical specs for Tata’s flagship models, along with the everyday driving benefits they bring:

| Powertrain | Engine | Max Power | Max Torque | Fuel Efficiency (approx.) | Key Benefit |
|------------|--------|-----------|------------|---------------------------|-------------|
| **1.5 L NA Revotron Petrol** | 1498 cc, 4‑cyl | 106 PS @ 6000 rpm | 145 Nm @ 2100 rpm | 18–20 kmpl | Smooth, low‑maintenance petrol drive for city and highway use. |
| **1.5 L TGDi Hyperion Petrol** | 1498 cc, 4‑cyl | 160 PS @ 5000 rpm | 255 Nm @ 1750‑4000 rpm | 17–19 kmpl | Strong acceleration and high torque for spirited driving and quick overtakes. |
| **1.5 L Kryojet Diesel** | 1497 cc, 4‑cyl | 118 PS @ 4000 rpm | 260 Nm @ 1500‑2750 rpm (MT) / 280 Nm @ 1500‑2750 rpm (AT) | 20–22 kmpl | Excellent low‑speed torque for heavy‑load city driving and better mileage on long trips. |

**Suspension & Braking**  
- Front: Independent, lower wishbone, McPherson strut with coil spring – gives a comfortable ride and precise steering.  
- Rear: Semi‑independent twist‑beam with coil spring and shock absorber – balances stability and cost.  
- Brakes: Front and rear disc brakes for reliable stopping power.

**Tires & Wheels**  
- Options range from 17‑inch steel to 19‑inch alloy wheels, with tyre sizes like 225/55 R19 (all‑season) or 215/65 R17 (city‑friendly).  
- Benefit: Choose a wheel/tyre combo that matches your driving style—sporty, comfortable, or rugged.

**Overall Benefit Summary**  
- **Power & Torque**: Enough for quick starts, overtaking, and efficient city cruising.  
- **Fuel Efficiency**: Competitive mileage across petrol and diesel options.  
- **Ride Comfort**: Balanced suspension keeps bumps at bay while maintaining handling.  
- **Safety**: Disc brakes and robust chassis give confidence on all roads.

If you’d like to see how a specific model stacks up or want to book a test drive, let me know!

---

### Turn 3: Lead Capture & Booking (`trace=d947fadde2`, `cold=0`)
- **User Query**: `I am interested in scheduling a consultation. My email is benchmark_user@example.com.`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `802.6 ms` (Client: `804.4 ms`, LLM TTFT: `392.6 ms`)
  - **Total Latency**: `1029.5 ms` (Client: `1039.2 ms`)
  - **Brochure RAG**: `0.0 ms` (Emb: `0.0 ms`, Qdrant: `0.0 ms`, Intent: `LEAD_SUBMISSION`)
  - **LLM Generation**: `495.9 ms`
  - **Database Critical Path**: `532.6 ms` (Component sum: `1101.8 ms`)
  - **History Fetch**: `302.1 ms`
  - **Tokens Generated**: `98` tokens (417.3 tok/s)

#### 🤖 Bot Response:

Sure! To set up a consultation, I’ll need a few details:

- **Name**  
- **Phone number** (so we can reach you)  
- **City**  
- **Preferred model** (or models you’re interested in)

Once you share those, I’ll forward your request to our team and you’ll receive a confirmation. You can also book directly here: https://tata.cars/support.html

Looking forward to helping you explore the right Tata vehicle!

---

### Turn 4: Multi-turn Context Follow-up (`trace=36855630ae`, `cold=0`)
- **User Query**: `What was the email I gave you earlier and what are the next steps?`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `734.3 ms` (Client: `736.5 ms`, LLM TTFT: `601.0 ms`)
  - **Total Latency**: `948.5 ms` (Client: `953.6 ms`)
  - **Brochure RAG**: `0.0 ms` (Emb: `0.0 ms`, Qdrant: `0.0 ms`, Intent: `MEMORY_RECALL`)
  - **LLM Generation**: `704.0 ms`
  - **Database Critical Path**: `244.0 ms` (Component sum: `348.3 ms`)
  - **History Fetch**: `132.5 ms`
  - **Tokens Generated**: `113` tokens (520.6 tok/s)

#### 🤖 Bot Response:

I’m sorry, but I can’t repeat the email address you shared.  

**Next steps:**

1. **Provide a few details** – name, phone number, city, and the model(s) you’re interested in.  
2. I’ll forward this information to our team so they can arrange a personalized consultation for you.  
3. You’ll receive a confirmation email with the appointment time and any additional information you need.  

Alternatively, you can schedule a test drive or get a quote directly here: https://tata.cars/support.html.

---
