# Custom Chatbot Latency & Response Benchmark Report

- **Bot ID**: `bot_fs0rz2ri`
- **Business Name**: **Tata Moters**
- **Persona Name**: NxtDrive
- **Benchmark Session**: `bench_sess_6ddec136`
- **Timestamp**: `2026-12-05 17:11:27`
- **LangSmith Project**: `DocuVortex-Prod`

---

## 1. Latency & Throughput Benchmark Summary

| Turn / Scenario | TTFT (ms) | RAG (ms) | Emb (ms) | Qdrant (ms) | LLM (ms) | DB Crit (ms) | Total (ms) | Tokens | Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Turn 1: Cold Start / Overview** | 10063.7 ms | 7074.7 ms | 1355.4 ms | 1306.0 ms | 4108.5 ms | 87.3 ms | 11271.0 ms | 537 | 442.2 tok/s |
| **Turn 2: Brochure / Technical Lookup** | 2874.2 ms | 2174.6 ms | 1184.5 ms | 971.4 ms | 2221.6 ms | 103.5 ms | 4500.6 ms | 722 | 442.2 tok/s |
| **Turn 3: Lead Capture & Booking** | 1062.9 ms | 0.0 ms | 0.0 ms | 0.0 ms | 1093.7 ms | 551.3 ms | 1645.9 ms | 200 | 341.5 tok/s |
| **Turn 4: Multi-turn Context Follow-up** | 845.0 ms | 0.0 ms | 0.0 ms | 0.0 ms | 858.9 ms | 244.8 ms | 1103.8 ms | 140 | 534.6 tok/s |
| **AVERAGE** | **3711.5 ms** | **2312.3 ms** | **635.0 ms** | **569.4 ms** | **2070.7 ms** | **246.7 ms** | **4630.3 ms** | **399.8** | **440.1 tok/s** |

---

## 2. Turn-by-Turn User Queries, Full Responses & Latency Breakdown

### Turn 1: Cold Start / Overview (`trace=e19d14daa2`, `cold=1`)
- **User Query**: `Hello! What products, services, and pricing models do you offer?`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `10063.7 ms` (Client: `10213.4 ms`, LLM TTFT: `2988.4 ms`)
  - **Total Latency**: `11271.0 ms` (Client: `11427.8 ms`)
  - **Brochure RAG**: `7074.7 ms` (Emb: `1355.4 ms`, Qdrant: `1306.0 ms`, Intent: `BROCHURE_RAG`)
  - **LLM Generation**: `4108.5 ms`
  - **Database Critical Path**: `87.3 ms` (Component sum: `5724.1 ms`)
  - **History Fetch**: `2818.5 ms`
  - **Tokens Generated**: `537` tokens (442.2 tok/s)

#### 🤖 Bot Response:

**What Tata Motors offers**

| Category | What you get | How to access it |
|----------|--------------|------------------|
| **Digital showroom & online buying** | Browse the full Tata Cars portfolio (SUVs, hatchbacks, sedans) and place a purchase order online. | Visit **[tata.cars](https://tata.cars)** and select *Buy Online*. |
| **Test‑drive booking** | Flexible slots – hour, day, weekend – at a dealer near you. | Tell me your city and preferred model; I’ll set up the booking. |
| **Service & maintenance** | Schedule service appointments, get cost estimates, and locate the nearest service centre. | Use **[tata.cars/support.html](https://tata.cars/support.html)** or request a booking here. |
| **Dealer locator & on‑road quotes** | Find authorized dealers, check stock, and receive city‑specific on‑road pricing and financing options. | Provide your city; I’ll share the nearest dealer details. |
| **NeuPass rewards** | Earn points and enjoy exclusive benefits for Tata Cars owners. | Eligible customers can view their balance and redeem rewards via the Tata Cars app or by contacting support. |
| **Roadside assistance** | 24 × 7 emergency call & breakdown support in selected cities. | Dial **1800 209 8282** (Sierra Premium helpline) or the local emergency number listed by your dealer. |

### Pricing model overview
- **Ex‑showroom price** varies by model, trim level, and optional accessories.  
- **On‑road price** adds city‑specific taxes, registration, insurance, and dealer fees.  
- **Financing & EMI plans** are offered through partner banks; terms depend on loan amount, tenure, and credit profile.  

Because exact figures differ by location and configuration, I can’t provide a fixed price here. I can:

1. **Connect you with the nearest authorized dealer** for a personalized on‑road quote, or  
2. **Arrange a test‑drive** so you can experience the model before deciding.

### Next step
Which of the following would help you most right now?

- Pick a model you’re interested in (e.g., Tata Safari, Harrier, Tiago) – I’ll suggest the best fit and set up a test‑drive.  
- Get the contact details of the nearest dealer for a detailed price quote.  
- Book a service appointment or learn about NeuPass rewards.

Let me know your preference, and we’ll move forward.

---

### Turn 2: Brochure / Technical Lookup (`trace=115725e27b`, `cold=0`)
- **User Query**: `Can you check your technical brochures and tell me the key specs and benefits?`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `2874.2 ms` (Client: `2876.1 ms`, LLM TTFT: `698.5 ms`)
  - **Total Latency**: `4500.6 ms` (Client: `4508.8 ms`)
  - **Brochure RAG**: `2174.6 ms` (Emb: `1184.5 ms`, Qdrant: `971.4 ms`, Intent: `BROCHURE_RAG`)
  - **LLM Generation**: `2221.6 ms`
  - **Database Critical Path**: `103.5 ms` (Component sum: `364.2 ms`)
  - **History Fetch**: `146.7 ms`
  - **Tokens Generated**: `722` tokens (442.2 tok/s)

#### 🤖 Bot Response:

### Key Technical Specs (from Tata Motors brochures)

| Powertrain | Fuel type | Displacement | Max Power | Max Torque | Typical benefit |
|------------|-----------|--------------|-----------|------------|-----------------|
| **1.5 L NA Revotron** | Petrol – naturally aspirated | 1498 cc, 4‑cyl | 106 PS @ 6000 rpm | 145 Nm @ 2100 rpm | Smooth, fuel‑efficient city cruising; low‑maintenance engine. |
| **1.5 L TGDi Hyperion** | Petrol – turbo‑charged direct injection | 1498 cc, 4‑cyl | 160 PS @ 5000 rpm | 255 Nm @ 1750‑4000 rpm | Strong acceleration and overtaking power; better torque at low revs for highway merging. |
| **1.5 L Kryojet Diesel** | Diesel – CRDi | 1497 cc, 4‑cyl | 118 PS @ 4000 rpm | 260 Nm (MT) / 280 Nm (AT) @ 1500‑2750 rpm | High low‑end torque for heavy loads and long‑distance efficiency; lower running cost. |

#### Suspension & Braking (common across most Tata SUVs & sedans)

| Component | Design | Driving advantage |
|-----------|--------|-------------------|
| **Front suspension** | Independent lower wishbone, McPherson strut with coil spring | Precise steering response, comfortable ride over bumps. |
| **Rear suspension** | Semi‑independent twist‑beam with coil spring and shock absorber | Stable rear handling, good load‑carrying capacity. |
| **Brakes** | Front + rear disc (standard on higher trims) | Strong, consistent stopping power, especially in wet conditions. |

#### Wheels & Tyres (selected sizes)

- 5 R17 alloy, 225/60 R18 alloy, 225/55 R19 alloy, 215/65 R17 steel (variant‑dependent).  
- Larger alloy wheels improve grip and give a more premium stance, while steel wheels offer durability for rough roads.

### Translating specs into everyday benefits

| Spec | What it means for you |
|------|-----------------------|
| **Higher torque at low rpm (Turbo‑charged & Diesel)** | Easier hill climbs, smoother overtaking, less need to down‑shift. |
| **Turbo‑charged petrol (TGDi)** | Sportier feel without sacrificing fuel economy; ideal for city + occasional highway use. |
| **Independent front suspension** | Better road‑feedback and comfort on uneven city streets. |
| **Disc brakes front & rear** | Shorter braking distances, more confidence in stop‑and‑go traffic. |
| **All‑metal alloy wheels** | Enhanced handling, reduced unsprung weight → smoother ride and better fuel efficiency. |

---

### Next step: Experience it yourself

The quickest way to feel these benefits is a **test drive**. I can arrange a flexible slot (hour, day, or weekend) at a dealer near you. Just let me know:

1. Your city (or nearest locality)  
2. Preferred model or powertrain (e.g., TGDi petrol, Diesel)  
3. Preferred date/time window  

I’ll lock in the booking and send you the confirmation details. Let’s get you behind the wheel!

---

### Turn 3: Lead Capture & Booking (`trace=5a39483f5a`, `cold=0`)
- **User Query**: `I am interested in scheduling a consultation. My email is benchmark_user@example.com.`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `1062.9 ms` (Client: `1064.0 ms`, LLM TTFT: `673.4 ms`)
  - **Total Latency**: `1645.9 ms` (Client: `1649.6 ms`)
  - **Brochure RAG**: `0.0 ms` (Emb: `0.0 ms`, Qdrant: `0.0 ms`, Intent: `LEAD_SUBMISSION`)
  - **LLM Generation**: `1093.7 ms`
  - **Database Critical Path**: `551.3 ms` (Component sum: `1053.1 ms`)
  - **History Fetch**: `271.2 ms`
  - **Tokens Generated**: `200` tokens (341.5 tok/s)

#### 🤖 Bot Response:

Got it – I’ve noted your email.

To set up a consultation, I’ll need a few more details so we can match you with the right Tata Cars specialist and the nearest dealer:

| Required info | Why we need it |
|---------------|----------------|
| **Full name** | Personalised booking and follow‑up |
| **Phone number** | Quick confirmation of the appointment |
| **City / locality** | Locate the closest authorized dealer |
| **Preferred model or powertrain** (e.g., Tata Harrier TGDi, Safari Diesel) | Ensure the right vehicle is ready for you |
| **Preferred date / time window** (hour, day, weekend) | Fit the schedule that works best for you |

Please share the above details, and I’ll lock in your consultation right away. If you’d rather handle the request directly, you can also complete the form at **[tata.cars/support.html](https://tata.cars/support.html)**.

---

### Turn 4: Multi-turn Context Follow-up (`trace=ec6c43f7e5`, `cold=0`)
- **User Query**: `What was the email I gave you earlier and what are the next steps?`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `845.0 ms` (Client: `845.7 ms`, LLM TTFT: `702.5 ms`)
  - **Total Latency**: `1103.8 ms` (Client: `1107.5 ms`)
  - **Brochure RAG**: `0.0 ms` (Emb: `0.0 ms`, Qdrant: `0.0 ms`, Intent: `MEMORY_RECALL`)
  - **LLM Generation**: `858.9 ms`
  - **Database Critical Path**: `244.8 ms` (Component sum: `356.7 ms`)
  - **History Fetch**: `142.2 ms`
  - **Tokens Generated**: `140` tokens (534.6 tok/s)

#### 🤖 Bot Response:

You shared the email **benchmark_user@example.com**.  
To move forward with your consultation, please provide:

1. **Full name**  
2. **Phone number** (for quick confirmation)  
3. **City or nearest locality**  
4. **Preferred Tata Cars model or powertrain** (e.g., TGDi petrol, Diesel)  
5. **Preferred date/time window** (hour, day, or weekend)

Once I have those details, I’ll schedule the consultation and send you a confirmation. If you’d rather fill this out directly, you can use the form at **[tata.cars/support.html](https://tata.cars/support.html)**.

---
