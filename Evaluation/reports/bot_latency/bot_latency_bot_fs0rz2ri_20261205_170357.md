# Custom Chatbot Latency & Response Benchmark Report

- **Bot ID**: `bot_fs0rz2ri`
- **Business Name**: **Tata Moters**
- **Persona Name**: NxtDrive
- **Benchmark Session**: `bench_sess_9f08ac57`
- **Timestamp**: `2026-12-05 17:03:57`
- **LangSmith Project**: `DocuVortex-Prod`

---

## 1. Latency & Throughput Benchmark Summary

| Turn / Scenario | TTFT (ms) | RAG (ms) | Emb (ms) | Qdrant (ms) | LLM (ms) | DB Crit (ms) | Total (ms) | Tokens | Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Turn 1: Cold Start / Overview** | 10724.5 ms | 7504.9 ms | 638.7 ms | 858.3 ms | 4389.8 ms | 112.4 ms | 12007.4 ms | 557 | 432.8 tok/s |
| **Turn 2: Brochure / Technical Lookup** | 3921.3 ms | 2876.6 ms | 1394.8 ms | 1464.6 ms | 2932.1 ms | 115.9 ms | 5925.2 ms | 915 | 454.3 tok/s |
| **Turn 3: Lead Capture & Booking** | 1647.7 ms | 929.8 ms | 510.3 ms | 399.7 ms | 855.4 ms | 249.6 ms | 2035.8 ms | 125 | 315.0 tok/s |
| **Turn 4: Multi-turn Context Follow-up** | 1407.3 ms | 892.8 ms | 458.6 ms | 411.8 ms | 807.8 ms | 113.7 ms | 1815.0 ms | 135 | 327.1 tok/s |
| **AVERAGE** | **4425.2 ms** | **3051.0 ms** | **750.6 ms** | **783.6 ms** | **2246.3 ms** | **147.9 ms** | **5445.8 ms** | **433.0** | **382.3 tok/s** |

---

## 2. Turn-by-Turn User Queries, Full Responses & Latency Breakdown

### Turn 1: Cold Start / Overview (`trace=16d8e6b4c9`, `cold=1`)
- **User Query**: `Hello! What products, services, and pricing models do you offer?`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `10724.5 ms` (Client: `10897.4 ms`, LLM TTFT: `3219.1 ms`)
  - **Total Latency**: `12007.4 ms` (Client: `12184.5 ms`)
  - **Brochure RAG**: `7504.9 ms` (Emb: `638.7 ms`, Qdrant: `858.3 ms`, Intent: `-`)
  - **LLM Generation**: `4389.8 ms`
  - **Database Critical Path**: `112.4 ms` (Component sum: `5803.6 ms`)
  - **History Fetch**: `2845.7 ms`
  - **Tokens Generated**: `557` tokens (432.8 tok/s)

#### 🤖 Bot Response:

**What Tata Motors offers**

| Category | What you get | How to proceed |
|----------|--------------|----------------|
| **Digital showroom & online buying** | Browse the full Tata Cars range (SUVs, hatchbacks, sedans) and place a purchase order online. | Let me know which segment interests you (e.g., family SUV, city hatchback) and I’ll suggest the best‑fit models. |
| **Test‑drive booking** | Flexible slots – hour, day, weekend – at a dealer near you. | I can lock in a convenient slot right now. |
| **Service & maintenance** | Schedule service appointments, get cost estimates, and access genuine parts. | Provide your city and vehicle details to book. |
| **Dealer locator & on‑road quotes** | Connect with authorized dealers for stock availability, financing, and on‑road pricing (ex‑showroom + RTO + insurance). | Share your city and preferred model; I’ll share the nearest dealer link. |
| **NeuPass rewards** | Earn points & benefits on purchases, services, and referrals (eligible customers). | I can give a quick overview or direct you to support for enrollment. |
| **Roadside assistance** | 24 × 7 emergency call & breakdown support in selected cities. | Dial **1800 209 8282** for immediate help. |
| **Additional services** | Subscription‑based connectivity (IRA 2.0 Connect), infotainment upgrades (JBL, Harman, Dolby Atmos), and optional ventilated second‑row seats on 6‑seater variants. | Ask for details on any feature you’re curious about. |

### Pricing model basics
- **Ex‑showroom price** – the base price of the vehicle.
- **On‑road price** – ex‑showroom + RTO, insurance, registration, and any dealer‑specific fees.
- **Financing & EMI options** – available through Tata Finance or partner banks; terms vary by model and credit profile.
- **Subscription services** (e.g., IRA 2.0 Connect) are billed annually after the first free year.

*Exact on‑road figures differ by city and dealer, so I’ll connect you with the nearest authorized dealer for a precise quote.*

---

#### Quick next step
To get you on the road faster, would you like to:

1. **Book a test drive** (pick a date/time and model), or  
2. **Explore a shortlist of models** based on your usage (e.g., daily commute, weekend adventures)?

Just let me know your preference and any city you’re in, and we’ll move forward.

---

### Turn 2: Brochure / Technical Lookup (`trace=2297171574`, `cold=0`)
- **User Query**: `Can you check your technical brochures and tell me the key specs and benefits?`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `3921.3 ms` (Client: `3922.4 ms`, LLM TTFT: `1044.0 ms`)
  - **Total Latency**: `5925.2 ms` (Client: `5936.4 ms`)
  - **Brochure RAG**: `2876.6 ms` (Emb: `1394.8 ms`, Qdrant: `1464.6 ms`, Intent: `-`)
  - **LLM Generation**: `2932.1 ms`
  - **Database Critical Path**: `115.9 ms` (Component sum: `409.5 ms`)
  - **History Fetch**: `174.0 ms`
  - **Tokens Generated**: `915` tokens (454.3 tok/s)

#### 🤖 Bot Response:

## Key technical specifications (from the Tata Cars brochure)

| Area | Specification | What it means for you |
|------|----------------|-----------------------|
| **Engine options** | • 1.5 L NA Revotron Petrol – 106 PS @ 6000 rpm, 145 Nm @ 2100 rpm  <br>• 1.5 L TGDi Hyperion Petrol – 160 PS @ 5000 rpm, 255 Nm @ 1750‑4000 rpm  <br>• 1.5 L Kryojet Diesel – 118 PS @ 4000 rpm, 260 Nm (MT) / 280 Nm (AT) @ 1500‑2750 rpm | • **Petrol NA** – smooth, fuel‑efficient drive for city commuting.<br>• **Turbo‑charged TGDi** – higher power and torque for confident overtaking and highway cruising, while still keeping mileage good.<br>• **Turbo‑charged Diesel** – strong low‑end torque gives effortless pull‑away on hills and heavy loads, ideal for long‑distance trips. |
| **Displacement** | 1497‑1498 cc, 4‑cylinder | Compact engine size delivers good fuel economy without compromising on performance. |
| **Suspension** | Front: Independent lower wishbone, McPherson strut with coil spring  <br>Rear: Semi‑independent twist‑beam with coil spring and shock absorber  <br>Variants: *Pure L / Pure L (O) / Pure+ L* (front) and *Pure L / Pure L (O) / Pure+ L* (rear) – also *Adventure+ L* and *Accomplished* trims | • **Independent front** – better road‑holding and comfort on uneven surfaces.<br>• **Twist‑beam rear** – robust, low‑maintenance setup that keeps ride quality stable.<br>• **Trim‑specific tuning** (Adventure+, Accomplished) tailors stiffness for sporty or comfort‑focused driving. |
| **Braking system** | Front & rear disc brakes (standard on most variants) | Consistent, reliable stopping power in all conditions; shorter braking distances give added safety. |
| **Wheel & tyre sizes** | • 5 R17 alloy  <br>• 225/60 R18 alloy  <br>• 215/65 R17 steel (base)  <br>• 225/55 R19 alloy (premium) | Larger‑diameter alloy wheels improve grip, stability and give a more premium look, while the steel option keeps cost down for entry‑level trims. |
| **Transmission** | Manual (MT) and Automatic (AT) options across diesel and petrol engines | Choose **MT** for greater driver engagement and fuel savings, or **AT** for effortless city traffic handling. |
| **Safety & chassis** | Rigid body structure, high‑strength steel, multiple airbags (as per variant) | Enhanced crash protection and occupant safety across the lineup. |

### How these specs translate into everyday benefits

- **Power & torque** – Easy overtaking on highways, smooth acceleration from standstill, and confident performance when the road climbs.
- **Fuel efficiency** – Small‑displacement engines with modern combustion (Revotron, TGDi, Kryojet) keep running costs low, whether you run on petrol or diesel.
- **Ride comfort** – Independent front suspension and tuned rear twist‑beam absorb bumps, delivering a composed ride on city potholes and long highway stretches.
- **Safety** – Disc brakes on both axles and a strong body shell give you predictable stopping and protection in a collision.
- **Versatility** – Multiple wheel sizes let you pick a sportier look with larger alloys or a budget‑friendly steel set without sacrificing handling.
- **Choice of transmission** – Manual for those who enjoy control; Automatic for stress‑free city driving.

---

### Next step
If any of these specifications catch your eye, let me know which segment you’re interested in (e.g., compact SUV, hatchback, sedan) and your typical driving needs. I can then suggest 2‑3 models that best match those requirements and arrange a **flexible test‑drive** at a dealer near you.

---

### Turn 3: Lead Capture & Booking (`trace=d4adc0f451`, `cold=0`)
- **User Query**: `I am interested in scheduling a consultation. My email is benchmark_user@example.com.`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `1647.7 ms` (Client: `1649.4 ms`, LLM TTFT: `716.7 ms`)
  - **Total Latency**: `2035.8 ms` (Client: `2046.2 ms`)
  - **Brochure RAG**: `929.8 ms` (Emb: `510.3 ms`, Qdrant: `399.7 ms`, Intent: `-`)
  - **LLM Generation**: `855.4 ms`
  - **Database Critical Path**: `249.6 ms` (Component sum: `1372.4 ms`)
  - **History Fetch**: `335.1 ms`
  - **Tokens Generated**: `125` tokens (315.0 tok/s)

#### 🤖 Bot Response:

Sure thing! Let’s get your consultation scheduled.

**Please share the following details so we can set it up:**

- **Name**  
- **Phone number**  
- **City / area**  
- **Preferred model or type of vehicle** (e.g., SUV, hatchback, sedan)  

Once I have that, I’ll forward your request to our support team and you’ll receive a confirmation shortly. You can also reach out directly at the support portal:  

🔗 [Tata Cars Support](https://tata.cars/support.html)  

Looking forward to helping you find the perfect Tata!

---

### Turn 4: Multi-turn Context Follow-up (`trace=d27e8d6c03`, `cold=0`)
- **User Query**: `What was the email I gave you earlier and what are the next steps?`
- **Latency Breakdown**:
  - **TTFT (Time to First Token)**: `1407.3 ms` (Client: `1409.1 ms`, LLM TTFT: `513.7 ms`)
  - **Total Latency**: `1815.0 ms` (Client: `1821.8 ms`)
  - **Brochure RAG**: `892.8 ms` (Emb: `458.6 ms`, Qdrant: `411.8 ms`, Intent: `-`)
  - **LLM Generation**: `807.8 ms`
  - **Database Critical Path**: `113.7 ms` (Component sum: `387.0 ms`)
  - **History Fetch**: `162.2 ms`
  - **Tokens Generated**: `135` tokens (327.1 tok/s)

#### 🤖 Bot Response:

I’ve captured the email you provided and stored it securely.  

**Next steps**

1. **Provide your name, phone number, city and the model you’re interested in** (or the vehicle segment you’d like to explore).  
2. I’ll forward those details to our support team, who will arrange a personalized consultation and send you a confirmation.  
3. You’ll receive a follow‑up email (to the address you shared) with the appointment details and any additional information you may need.  

You can also initiate the same process directly via our support portal:  

🔗 [Tata Cars Support](https://tata.cars/support.html)

---
