# Custom Chatbot Latency & Response Benchmark Report

- **Bot ID**: `bot_fs0rz2ri`
- **Business Name**: **Tata Moters**
- **Persona Name**: NxtDrive
- **Benchmark Session**: `bench_sess_08825eba`
- **Timestamp**: `2026-12-05 16:58:33`
- **LangSmith Project**: `DocuVortex-Prod`

---

## 1. Latency & Throughput Benchmark Summary

| Turn / Scenario | TTFT (ms) | RAG (ms) | Emb (ms) | Qdrant (ms) | LLM (ms) | DB Crit (ms) | Total (ms) | Tokens | Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Turn 1: Cold Start / Overview** | 15384.7 ms | 12279.0 ms | 525.0 ms | 972.6 ms | 3984.3 ms | 111.1 ms | 16375.1 ms | 419 | 421.9 tok/s |
| **Turn 2: Brochure / Technical Lookup** | 3014.5 ms | 2372.8 ms | 985.1 ms | 1211.2 ms | 2558.7 ms | 114.9 ms | 5047.0 ms | 767 | 376.6 tok/s |
| **Turn 3: Lead Capture & Booking** | 2120.4 ms | 1239.1 ms | 577.8 ms | 496.7 ms | 1277.6 ms | 227.0 ms | 2744.4 ms | 246 | 389.3 tok/s |
| **Turn 4: Multi-turn Context Follow-up** | 1870.5 ms | 1190.0 ms | 498.4 ms | 532.3 ms | 880.1 ms | 99.7 ms | 2170.5 ms | 173 | 560.0 tok/s |
| **AVERAGE** | **5597.5 ms** | **4270.2 ms** | **646.6 ms** | **803.2 ms** | **2175.2 ms** | **138.2 ms** | **6584.2 ms** | **401.2** | **436.9 tok/s** |

---

## 2. Turn-by-Turn User Queries, Full Responses & Latency Breakdown

### Turn 1: Cold Start / Overview (`trace=1f956c872e`, `cold=1`)
- **User Query**: `Hello! What products, services, and pricing models do you offer?`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `15384.7 ms` (Client: `15514.6 ms`, LLM TTFT: `3104.9 ms`)
  - **Total Latency**: `16375.1 ms` (Client: `16507.6 ms`)
  - **Brochure RAG**: `12279.0 ms` (Emb: `525.0 ms`, Qdrant: `972.6 ms`, Intent: `-`)
  - **LLM Generation**: `3984.3 ms`
  - **Database Critical Path**: `111.1 ms` (Component sum: `3381.1 ms`)
  - **History Fetch**: `119.7 ms`
  - **Tokens Generated**: `419` tokens (421.9 tok/s)

#### 🤖 Bot Response:

**What Tata Motors offers**

| Category | What you get | How to proceed |
|----------|--------------|----------------|
| **Product portfolio** | • SUVs, hatchbacks, sedans – all available through the **TATA.CARS digital showroom**.<br>• Latest tech features (Android Auto, Apple CarPlay, JBL sound, etc.) and safety suites (Adaptive Cruise Control, Intelligent Speed Assist, lane‑centering). | Browse models online or let me suggest a few that match your needs. |
| **Customer‑facing services** | • **Flexible test‑drive booking** – choose an hour, a day, or a weekend slot.<br>• **Service appointment scheduling** and cost estimates.<br>• **Dealer locator** for on‑road quotes, stock checks, and local offers.<br>• **NeuPass rewards** for eligible owners.<br>• **Roadside assistance** (1800 209 8282) in supported cities. | Tell me which service you’d like to start with, and I’ll guide you through. |
| **Pricing approach** | • Prices are built from **ex‑showroom price** + RTO, insurance, and other on‑road charges.<br>• Financing, EMI plans, and dealer‑specific discounts are handled by the authorized dealer in your city.<br>• Exact on‑road figures are not disclosed here to avoid inaccuracies; the dealer will provide a detailed quote. | If you’re ready for a personalized quote, I can connect you to the nearest dealer or arrange a callback. |

---

### Next step: Find the right model for you
To narrow down the best‑fit vehicles, could you let me know:

1. **Vehicle type you’re interested in** – SUV, hatchback, or sedan?  
2. **Primary use** – city commuting, weekend get‑aways, family trips, etc.

Once I have a bit more context, I’ll recommend 2‑3 models and we can lock in a test‑drive slot right away.

---

### Turn 2: Brochure / Technical Lookup (`trace=701d275d68`, `cold=0`)
- **User Query**: `Can you check your technical brochures and tell me the key specs and benefits?`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `3014.5 ms` (Client: `3015.3 ms`, LLM TTFT: `640.9 ms`)
  - **Total Latency**: `5047.0 ms` (Client: `5051.8 ms`)
  - **Brochure RAG**: `2372.8 ms` (Emb: `985.1 ms`, Qdrant: `1211.2 ms`, Intent: `-`)
  - **LLM Generation**: `2558.7 ms`
  - **Database Critical Path**: `114.9 ms` (Component sum: `406.0 ms`)
  - **History Fetch**: `149.7 ms`
  - **Tokens Generated**: `767` tokens (376.6 tok/s)

#### 🤖 Bot Response:

## Key Technical Specs (from the Tata Motors brochure)

| Powertrain | Fuel Type | Displacement | Max Power | Max Torque | Typical Benefits |
|------------|-----------|--------------|-----------|------------|------------------|
| **1.5 L NA Revotron** | Petrol – Naturally Aspirated | 1498 cc, 4‑cyl | 106 PS @ 6000 rpm | 145 Nm @ 2100 rpm | • Smooth, linear power delivery – ideal for city traffic.<br>• Good fuel economy for daily commuting. |
| **1.5 L TGDi Hyperion** | Petrol – Turbo‑charged Direct Injection | 1498 cc, 4‑cyl | 160 PS @ 5000 rpm | 255 Nm @ 1750‑4000 rpm | • Strong acceleration for highway overtakes.<br>• High torque low down‑shift – easy overtaking and hill climbs.<br>• Efficient thanks to direct‑injection technology. |
| **1.5 L Kryojet** | Diesel – CRDi | 1497 cc, 4‑cyl | 118 PS @ 4000 rpm | 260 Nm (MT) / 280 Nm (AT) @ 1500‑2750 rpm | • Best‑in‑class low‑rpm torque – effortless city cruising and load‑carrying.<br>• Superior fuel efficiency for long‑distance runs. |

### Chassis & Suspension (common across variants)

| Component | Configuration | Driving Benefit |
|-----------|----------------|-----------------|
| **Front suspension** | Independent lower wishbone, McPherson strut with coil spring (Pure L / Pure L(O) / Pure+ L) | Precise steering response, comfortable ride over uneven roads. |
| **Rear suspension** | Semi‑independent twist‑beam with coil spring and shock absorber (Pure L / Pure L(O) / Pure+ L) | Stable rear‑wheel control, good load‑carrying capacity. |
| **Wheel options** | 5 R17, 225/60 R18, 215/65 R17, 225/55 R19 (alloy or steel depending on trim) | Wider wheels improve grip and road‑holding; alloy wheels reduce unsprung weight for better handling. |

### Translating Specs into Everyday Benefits

- **Power & Torque** – The TGDi’s 160 PS and 255 Nm give brisk acceleration, making highway merges and overtakes effortless. The diesel’s 280 Nm at low rpm means you won’t feel the engine strain when climbing hills or carrying a full family.
- **Fuel Efficiency** – Naturally aspirated petrol and diesel engines are tuned for low‑fuel consumption, saving you money on daily runs.
- **Ride Comfort** – Independent front suspension and a well‑tuned rear twist‑beam keep cabin vibrations low, so long trips feel relaxed.
- **Safety & Control** – Wider alloy wheels paired with the suspension setup provide better road contact, enhancing stability during cornering and wet‑road driving.

---

### What’s next?

If any of these specifications line up with what you’re looking for, the best way to feel the difference is a **test drive**. I can help you book a flexible slot (hour, day, or weekend) at a dealer near you. Just let me know:

1. Your preferred model or powertrain (Petrol NA, Petrol TGDi, Diesel).  
2. Your city or nearest location.  
3. A convenient date/time window.

We’ll get you behind the wheel quickly.

---

### Turn 3: Lead Capture & Booking (`trace=e5355bd05c`, `cold=0`)
- **User Query**: `I am interested in scheduling a consultation. My email is benchmark_user@example.com.`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `2120.4 ms` (Client: `2121.8 ms`, LLM TTFT: `756.9 ms`)
  - **Total Latency**: `2744.4 ms` (Client: `2753.8 ms`)
  - **Brochure RAG**: `1239.1 ms` (Emb: `577.8 ms`, Qdrant: `496.7 ms`, Intent: `-`)
  - **LLM Generation**: `1277.6 ms`
  - **Database Critical Path**: `227.0 ms` (Component sum: `511.5 ms`)
  - **History Fetch**: `145.2 ms`
  - **Tokens Generated**: `246` tokens (389.3 tok/s)

#### 🤖 Bot Response:

**Consultation request received** – thank you for sharing your email.

To set up the consultation (and optionally a test‑drive slot), I’ll need a few more details:

| Required info | Why we need it |
|---------------|----------------|
| **Full name** | Personalise the booking and any follow‑up communication. |
| **Phone number** | Our team may need to confirm the appointment or share a dealer‑specific quote. |
| **City / nearest Tata Motors dealer** | To connect you with the right location for a test drive or on‑road quote. |
| **Preferred model or powertrain** (e.g., SUV – TGDi, Sedan – Diesel, etc.) | Helps us prepare the most relevant information for you. |
| **Preferred date / time window** (hour, day, or weekend) | We can lock in a slot that fits your schedule. |

Please share the missing details at your convenience, and I’ll arrange the consultation right away.  

If you prefer to handle the booking yourself, you can also start the process here: **[Tata Cars Support – Book a Test Drive / Consultation](https://tata.cars/support.html)**.

---

### Turn 4: Multi-turn Context Follow-up (`trace=111897d80c`, `cold=0`)
- **User Query**: `What was the email I gave you earlier and what are the next steps?`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `1870.5 ms` (Client: `1871.7 ms`, LLM TTFT: `679.8 ms`)
  - **Total Latency**: `2170.5 ms` (Client: `2180.6 ms`)
  - **Brochure RAG**: `1190.0 ms` (Emb: `498.4 ms`, Qdrant: `532.3 ms`, Intent: `-`)
  - **LLM Generation**: `880.1 ms`
  - **Database Critical Path**: `99.7 ms` (Component sum: `379.2 ms`)
  - **History Fetch**: `138.3 ms`
  - **Tokens Generated**: `173` tokens (560.0 tok/s)

#### 🤖 Bot Response:

I’ve noted the email you shared earlier.  

### Next steps

1. **Provide a few more details** so we can set up the consultation and, if you’d like, a test‑drive slot:
   - Your full name  
   - Phone number  
   - City or nearest Tata Motors dealer  
   - Preferred model or powertrain (e.g., SUV – TGDi, Sedan – Diesel, etc.)  
   - A convenient date/time window (hour, day, or weekend)

2. **Once we have that information**, I’ll confirm the appointment and send you a calendar invite with all the details.

You can also start the booking directly here:  
**[Tata Cars Support – Book a Test Drive / Consultation](https://tata.cars/support.html)**

Let me know the details when you’re ready!

---
