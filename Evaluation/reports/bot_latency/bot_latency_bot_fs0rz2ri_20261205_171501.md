# Custom Chatbot Latency & Response Benchmark Report

- **Bot ID**: `bot_fs0rz2ri`
- **Business Name**: **Tata Moters**
- **Persona Name**: NxtDrive
- **Benchmark Session**: `bench_sess_b8ee5c6a`
- **Timestamp**: `2026-12-05 17:15:01`
- **LangSmith Project**: `DocuVortex-Prod`

---

## 1. Latency & Throughput Benchmark Summary

| Turn / Scenario | TTFT (ms) | RAG (ms) | Emb (ms) | Qdrant (ms) | LLM (ms) | DB Crit (ms) | Total (ms) | Tokens | Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Turn 1: Cold Start / Overview** | 2245.6 ms | 1501.6 ms | 862.0 ms | 613.8 ms | 969.6 ms | 83.7 ms | 2555.6 ms | 212 | 669.0 tok/s |
| **Turn 2: Brochure / Technical Lookup** | 1816.1 ms | 966.7 ms | 481.8 ms | 464.7 ms | 2136.6 ms | 105.4 ms | 3209.5 ms | 609 | 434.3 tok/s |
| **Turn 3: Lead Capture & Booking** | 1107.2 ms | 0.0 ms | 0.0 ms | 0.0 ms | 954.2 ms | 465.0 ms | 1420.4 ms | 106 | 332.8 tok/s |
| **Turn 4: Multi-turn Context Follow-up** | 926.3 ms | 0.0 ms | 0.0 ms | 0.0 ms | 1037.3 ms | 245.8 ms | 1283.7 ms | 115 | 317.6 tok/s |
| **AVERAGE** | **1523.8 ms** | **617.1 ms** | **335.9 ms** | **269.6 ms** | **1274.4 ms** | **225.0 ms** | **2117.3 ms** | **260.5** | **438.4 tok/s** |

---

## 2. Turn-by-Turn User Queries, Full Responses & Latency Breakdown

### Turn 1: Cold Start / Overview (`trace=125a6f161f`, `cold=1`)
- **User Query**: `Hello! What products, services, and pricing models do you offer?`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `2245.6 ms` (Client: `2343.3 ms`, LLM TTFT: `743.2 ms`)
  - **Total Latency**: `2555.6 ms` (Client: `2660.2 ms`)
  - **Brochure RAG**: `1501.6 ms` (Emb: `862.0 ms`, Qdrant: `613.8 ms`, Intent: `BROCHURE_RAG`)
  - **LLM Generation**: `969.6 ms`
  - **Database Critical Path**: `83.7 ms` (Component sum: `307.4 ms`)
  - **History Fetch**: `124.0 ms`
  - **Tokens Generated**: `212` tokens (669.0 tok/s)

#### 🤖 Bot Response:

We offer a full digital experience for Tata cars across SUVs, hatchbacks, and sedans.  
**Key services**  
- **Book a Test Drive** – schedule an hour, day, or weekend slot at a dealer of your choice.  
- **Service & Maintenance** – book appointments and get cost estimates through our support portal.  
- **Dealer Locator** – find authorised dealers for on‑road quotes, stock, and local offers.  
- **NeuPass Rewards** – earn and redeem points on eligible purchases and services.  
- **Roadside Assistance** – 24/7 help for breakdowns (18002098282).  

**Pricing**  
- Exact on‑road prices, RTO/insurance, discounts, and EMIs are set by dealers and vary by city and model.  
- We can connect you to a dealer for the most up‑to‑date quote and help you schedule a test drive to explore the car before you decide.  

Would you like to book a test drive or find a dealer near you?

---

### Turn 2: Brochure / Technical Lookup (`trace=20e971d2ba`, `cold=0`)
- **User Query**: `Can you check your technical brochures and tell me the key specs and benefits?`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `1816.1 ms` (Client: `1817.8 ms`, LLM TTFT: `848.5 ms`)
  - **Total Latency**: `3209.5 ms` (Client: `3220.2 ms`)
  - **Brochure RAG**: `966.7 ms` (Emb: `481.8 ms`, Qdrant: `464.7 ms`, Intent: `BROCHURE_RAG`)
  - **LLM Generation**: `2136.6 ms`
  - **Database Critical Path**: `105.4 ms` (Component sum: `386.0 ms`)
  - **History Fetch**: `140.5 ms`
  - **Tokens Generated**: `609` tokens (434.3 tok/s)

#### 🤖 Bot Response:

**Key specifications (from the Tata Safari brochure)**  

| Spec | What it means | Everyday benefit |
|------|---------------|------------------|
| **Engine options** | • 1.5 L NA Revotron Petrol – 106 PS, 145 Nm<br>• 1.5 L TGDi Hyperion Petrol – 160 PS, 255 Nm<br>• 1.5 L Kryojet Diesel – 118 PS, 260 Nm (MT) / 280 Nm (AT) | Choose the powertrain that matches your driving style: smooth city cruising with the NA petrol, strong overtaking and hill‑climbing with the TGDi, or high torque for heavy loads and long‑distance runs with the diesel. |
| **Torque curve** | Peak torque available from 1,500 rpm (diesel) or 2,100 rpm (petrol) | Immediate pull‑away and effortless acceleration without needing to rev high, making city traffic and highway merges easier. |
| **Suspension** | Front: Independent McPherson strut with coil spring (Pure L, Pure L(O), Pure+ L)<br>Rear: Semi‑independent twist‑beam with coil spring (Pure L, Pure L(O), Pure+ L) | Balanced ride comfort and stable handling on both rough roads and highways, reducing driver fatigue on long trips. |
| **Brakes** | Front & rear disc brakes (standard) | Consistent stopping power in wet or dry conditions, enhancing safety. |
| **Wheel options** | 17‑inch, 18‑inch, and 19‑inch alloy wheels (varies by trim) | Larger alloys improve road grip and give a more premium look, while smaller sizes help with fuel efficiency and maneuverability in tight city streets. |
| **Power‑train technology** | TGDi (Turbocharged Direct Injection) for petrol, CRDi for diesel | Better fuel efficiency and lower emissions without compromising performance. |

**Why these specs matter to you**

- **Performance that fits daily life** – Strong low‑end torque means you won’t have to push the accelerator hard to get moving, saving fuel and making city driving smoother.  
- **Comfort on any road** – The tuned suspension absorbs potholes and bumps, so you arrive at your destination feeling relaxed.  
- **Safety confidence** – Disc brakes on all wheels and stable handling give you predictable control in sudden stops or emergency maneuvers.  
- **Flexibility** – Multiple engine choices let you pick the balance of power, fuel economy, and running cost that suits your budget and usage pattern.

If any of these features catch your eye, we can narrow down the specific Safari trim that aligns best with your needs and book a test drive at a convenient time. Let me know your preferred city or the type of driving you do most, and we’ll get you set up.

---

### Turn 3: Lead Capture & Booking (`trace=4ef9a84221`, `cold=0`)
- **User Query**: `I am interested in scheduling a consultation. My email is benchmark_user@example.com.`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `1107.2 ms` (Client: `1109.1 ms`, LLM TTFT: `741.2 ms`)
  - **Total Latency**: `1420.4 ms` (Client: `1427.6 ms`)
  - **Brochure RAG**: `0.0 ms` (Emb: `0.0 ms`, Qdrant: `0.0 ms`, Intent: `LEAD_SUBMISSION`)
  - **LLM Generation**: `954.2 ms`
  - **Database Critical Path**: `465.0 ms` (Component sum: `969.4 ms`)
  - **History Fetch**: `265.7 ms`
  - **Tokens Generated**: `106` tokens (332.8 tok/s)

#### 🤖 Bot Response:

Great! To set up your consultation, I’ll need a few details:

1. **Full name**  
2. **Phone number** (so we can confirm the appointment)  
3. **City** – to connect you with the nearest authorised dealer  
4. **Preferred Tata model** you’d like to discuss (e.g., Safari, Nexon, Altroz)

Once I have this information, I’ll forward your request and you’ll receive a confirmation shortly. Feel free to share the details when you’re ready.

---

### Turn 4: Multi-turn Context Follow-up (`trace=c239524861`, `cold=0`)
- **User Query**: `What was the email I gave you earlier and what are the next steps?`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `926.3 ms` (Client: `927.4 ms`, LLM TTFT: `790.4 ms`)
  - **Total Latency**: `1283.7 ms` (Client: `1289.5 ms`)
  - **Brochure RAG**: `0.0 ms` (Emb: `0.0 ms`, Qdrant: `0.0 ms`, Intent: `MEMORY_RECALL`)
  - **LLM Generation**: `1037.3 ms`
  - **Database Critical Path**: `245.8 ms` (Component sum: `380.3 ms`)
  - **History Fetch**: `135.1 ms`
  - **Tokens Generated**: `115` tokens (317.6 tok/s)

#### 🤖 Bot Response:

I’ve captured your email address and will keep it confidential.  

**Next steps**

1. Provide your **full name**, **phone number**, **city**, and the **Tata model** you’d like to discuss.  
2. I’ll forward those details to our support team, who will arrange a consultation with the nearest authorised dealer.  
3. You’ll receive a confirmation email (to the address you shared) with the appointment time and any additional information you may need.

Whenever you’re ready, just share the missing details and we’ll get the consultation scheduled.

---
