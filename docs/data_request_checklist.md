# Data Request Checklist — Production Rollout Readiness

To transition the Nassau Candy Distributor Decision-Support System from **scenario-based exploration** to **operationally binding factory reallocation**, supply chain and finance teams must provide the following datasets:

| Priority | Required Dataset | Key Columns Needed | Why Required |
|---|---|---|---|
| **P0** | **Historical Shipment Origin Logs** | `Order ID`, `Product ID`, `Origin Factory`, `Dispatch Date`, `Actual Delivery Date` | Eliminates the missing `Origin Factory` assumption, resolves the synthetic `+2,000d` date shift, and measures true door-to-door transit time. |
| **P0** | **Carrier Freight Rate Tables** | `Origin ZIP`, `Dest ZIP/Zone`, `Service Level`, `Weight Tier`, `$/Shipment` or `$/Ton-Mile` | Replaces the placeholder linear freight assumption (`$/unit per 1,000 km`). |
| **P0** | **Factory Production Costs & Yield** | `Factory`, `Product ID`, `Variable Unit Cost`, `Fixed Line Cost`, `Changeover/Setup Cost` | Replaces constant SKU-level unit cost so true incremental profit (`ΔProfit`) is observable. |
| **P0** | **Plant Capacity & Line Compatibility** | `Factory`, `Line ID`, `Compatible Product IDs`, `Monthly Max Units`, `Scheduled Shifts` | Grounds MIP constraints in real engineering limits (e.g., chocolate tempering vs. sugar panning lines). |
| **P1** | **Tooling & Transfer Capital Estimates** | `Product ID`, `Target Factory`, `CapEx`, `Ramp-Up Weeks`, `Validation Cost` | Needed for NPV/payback period before relocating high-volume SKUs. |
| **P1** | **Actual Road Network Matrix** | `Factory`, `Dest City/ZIP`, `Driving km`, `Typical Transit Hours` (e.g., OSRM/Google Maps) | Eliminates Haversine × detour-factor approximation error. |
| **P2** | **Inventory & Service Level Targets** | `Promised Date`, `OTIF Flag`, `Stockout Events`, `Safety Stock Days`, `Damage/Return Qty` | Enables true ASCM SCOR Level-1 **Perfect Order Fulfillment (RL.1.1)** tracking. |
| **P2** | **SKU Master Data Cleanup** | `Product ID`, `Canonical Name`, `Division`, `Case Weight`, `Pallet Cube` | Resolves `'Wonka Bar -Scrumdiddlyumptious'`, `OTH-FIZ-56000` prefix mismatch, and freight weight pricing. |
