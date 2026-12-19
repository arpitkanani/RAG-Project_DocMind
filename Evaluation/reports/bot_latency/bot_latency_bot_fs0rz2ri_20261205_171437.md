# Custom Chatbot Latency & Response Benchmark Report

- **Bot ID**: `bot_fs0rz2ri`
- **Business Name**: **Tata Moters**
- **Persona Name**: NxtDrive
- **Benchmark Session**: `bench_sess_e6af84a4`
- **Timestamp**: `2026-12-05 17:14:37`
- **LangSmith Project**: `DocuVortex-Prod`

---

## 1. Latency & Throughput Benchmark Summary

| Turn / Scenario | TTFT (ms) | RAG (ms) | Emb (ms) | Qdrant (ms) | LLM (ms) | DB Crit (ms) | Total (ms) | Tokens | Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Turn 1: Cold Start / Overview** | 2533.6 ms | 1768.6 ms | 1103.5 ms | 642.8 ms | 975.7 ms | 107.1 ms | 2852.1 ms | 198 | 604.5 tok/s |
| **Turn 2: Brochure / Technical Lookup** | 1579.1 ms | 525.2 ms | 288.4 ms | 221.7 ms | 2307.5 ms | 92.1 ms | 2925.5 ms | 596 | 441.1 tok/s |
| **Turn 3: Lead Capture & Booking** | 1081.8 ms | 0.0 ms | 0.0 ms | 0.0 ms | 952.0 ms | 486.9 ms | 1439.6 ms | 122 | 333.9 tok/s |
| **Turn 4: Multi-turn Context Follow-up** | 637.7 ms | 0.0 ms | 0.0 ms | 0.0 ms | 578.0 ms | 269.9 ms | 848.6 ms | 109 | 496.9 tok/s |
| **AVERAGE** | **1458.0 ms** | **573.5 ms** | **348.0 ms** | **216.1 ms** | **1203.3 ms** | **239.0 ms** | **2016.5 ms** | **256.2** | **469.1 tok/s** |

---

## 2. Turn-by-Turn User Queries, Full Responses & Latency Breakdown

### Turn 1: Cold Start / Overview (`trace=e18bdd4a60`, `cold=1`)
- **User Query**: `Hello! What products, services, and pricing models do you offer?`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `2533.6 ms` (Client: `2611.4 ms`, LLM TTFT: `764.2 ms`)
  - **Total Latency**: `2852.1 ms` (Client: `2939.0 ms`)
  - **Brochure RAG**: `1768.6 ms` (Emb: `1103.5 ms`, Qdrant: `642.8 ms`, Intent: `BROCHURE_RAG`)
  - **LLM Generation**: `975.7 ms`
  - **Database Critical Path**: `107.1 ms` (Component sum: `402.6 ms`)
  - **History Fetch**: `147.8 ms`
  - **Tokens Generated**: `198` tokens (604.5 tok/s)

#### 🤖 Bot Response:

We offer a full digital experience for Tata cars across all segments—SUVs, hatchbacks, and sedans.  
**Key services**  
- **Flexible test‑drive booking** (hour, day, or weekend slots)  
- **Online buying** through the Tata.CARS showroom  
- **Dealer locator** for on‑road quotes, stock, and local offers  
- **Service & maintenance booking** via the support portal  
- **NeuPass rewards** for eligible owners  
- **Roadside assistance** (18002098282 for emergencies)  

**Pricing model**  
- On‑road prices are set by Tata Motors and vary by model, trim, city, and applicable taxes/insurance.  
- We provide the latest price quotes through authorized dealers; you can request a personalized quote via the dealer locator or by booking a test drive.  

Let me know which model or segment interests you, and I can suggest the best fit and help you book a test drive.

---

### Turn 2: Brochure / Technical Lookup (`trace=f081e1417e`, `cold=0`)
- **User Query**: `Can you check your technical brochures and tell me the key specs and benefits?`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `1579.1 ms` (Client: `1580.7 ms`, LLM TTFT: `1053.0 ms`)
  - **Total Latency**: `2925.5 ms` (Client: `2932.0 ms`)
  - **Brochure RAG**: `525.2 ms` (Emb: `288.4 ms`, Qdrant: `221.7 ms`, Intent: `BROCHURE_RAG`)
  - **LLM Generation**: `2307.5 ms`
  - **Database Critical Path**: `92.1 ms` (Component sum: `356.2 ms`)
  - **History Fetch**: `132.2 ms`
  - **Tokens Generated**: `596` tokens (441.1 tok/s)

#### 🤖 Bot Response:

**Key specifications (from the Tata Safari technical brochure)**  

| Spec | What it means | Everyday benefit |
|------|---------------|-------------------|
| **Engine options** – 1.5 L NA Revotron (Petrol) – 106 PS, 145 Nm | 1.5‑litre naturally‑aspirated engine delivering smooth power | Easy city driving with good fuel efficiency and low‑maintenance cost |
| **Engine options** – 1.5 L TGDi Hyperion (Petrol) – 160 PS, 255 Nm | Turbo‑charged direct‑injection unit with higher output | Stronger acceleration for highway overtakes and loaded trips |
| **Engine options** – 1.5 L Kryojet Diesel – 118 PS, 260 Nm (MT) / 280 Nm (AT) | Modern diesel with low‑end torque | Quick pick‑up from standstill, ideal for long‑distance cruising and better mileage |
| **Front suspension** – Independent lower wishbone, McPherson strut with coil spring | Modern geometry that keeps wheels in contact with road | Comfortable ride and stable handling on uneven surfaces |
| **Rear suspension** – Semi‑independent twist‑beam with coil spring | Simple, robust design for load‑carrying | Stable rear end, good load‑space utilisation |
| **Brake system** – Front & rear disc brakes (all‑disc) | Strong, consistent stopping power | Safer braking in city traffic and on highways |
| **Wheel options** – 17‑inch to 19‑inch alloy wheels (R17, R18, R19) | Larger wheels improve grip and give a premium look | Better road feel and a more commanding presence |
| **Power‑train variants** – NA, TGDi, CRDi | Multiple fuel‑type choices | Lets you pick the engine that matches your driving style and fuel‑cost preferences |

**Why these specs matter to you**

- **Performance & efficiency** – The turbo‑charged petrol and modern diesel units give you strong low‑end torque, meaning the SUV feels responsive when you merge onto a highway or carry a full load, while still delivering competitive fuel economy.  
- **Ride comfort** – Independent front suspension and a well‑tuned rear twist‑beam keep bumps absorbed, so daily commutes and longer trips feel smoother.  
- **Safety** – All‑disc brakes provide reliable stopping distances, an essential factor for a vehicle of this size.  
- **Versatility** – Multiple wheel sizes and engine choices let you tailor the Safari to city driving, weekend adventures, or long‑haul journeys without compromising on style.

If you have a particular model or segment in mind (e.g., hatchback, sedan, or another SUV), let me know and I can share the relevant specs and how they translate into real‑world benefits.

---

### Turn 3: Lead Capture & Booking (`trace=2f7015ad34`, `cold=0`)
- **User Query**: `I am interested in scheduling a consultation. My email is benchmark_user@example.com.`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `1081.8 ms` (Client: `1083.1 ms`, LLM TTFT: `704.4 ms`)
  - **Total Latency**: `1439.6 ms` (Client: `1448.5 ms`)
  - **Brochure RAG**: `0.0 ms` (Emb: `0.0 ms`, Qdrant: `0.0 ms`, Intent: `LEAD_SUBMISSION`)
  - **LLM Generation**: `952.0 ms`
  - **Database Critical Path**: `486.9 ms` (Component sum: `975.4 ms`)
  - **History Fetch**: `263.5 ms`
  - **Tokens Generated**: `122` tokens (333.9 tok/s)

#### 🤖 Bot Response:

To set up a consultation, I’ll need a few details so we can match you with the right Tata Motors specialist:

- **Full name**  
- **Phone number** (for quick follow‑up)  
- **City** (to connect you with the nearest authorized dealer)  
- **Preferred model or segment** you’d like to discuss (e.g., Safari SUV, Tiago hatchback, Altroz sedan)

Once I have this information, I’ll forward your request to our support team. You can also start the process directly at https://tata.cars/support.html.

---

### Turn 4: Multi-turn Context Follow-up (`trace=e2fca7f88b`, `cold=0`)
- **User Query**: `What was the email I gave you earlier and what are the next steps?`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `637.7 ms` (Client: `639.6 ms`, LLM TTFT: `475.7 ms`)
  - **Total Latency**: `848.6 ms` (Client: `859.0 ms`)
  - **Brochure RAG**: `0.0 ms` (Emb: `0.0 ms`, Qdrant: `0.0 ms`, Intent: `MEMORY_RECALL`)
  - **LLM Generation**: `578.0 ms`
  - **Database Critical Path**: `269.9 ms` (Component sum: `365.0 ms`)
  - **History Fetch**: `161.1 ms`
  - **Tokens Generated**: `109` tokens (496.9 tok/s)

#### 🤖 Bot Response:

I’ve logged the email you shared.  
To move forward with a consultation, could you please let me know:

1. Your full name  
2. Phone number (so we can reach you quickly)  
3. City or region you’re located in  
4. The Tata Motors model or segment you’re most interested in  

Once I have those details, I’ll forward your request to the right team and arrange a convenient time for you. You can also start the process directly at https://tata.cars/support.html.

---
