# Enterprise SaaS Service Level Agreement & Incident Response Policy

Source: CloudPlatform Enterprise Master Subscription Agreement — Schedule B (SLA & Incident Response, v2026.1).
Document ID: enterprise_saas_sla

## SLA-2026 Sec. 2.1 · Monthly Uptime Targets by Subscription Tier
CloudPlatform commits to the following Monthly Uptime Percentage targets measured across each calendar month, excluding scheduled maintenance windows: Enterprise Tier guarantees 99.95% monthly availability (at most 21.6 minutes of unscheduled downtime per 30-day month); Business Tier guarantees 99.90% monthly availability (at most 43.2 minutes of unscheduled downtime); and Standard Tier guarantees 99.50% monthly availability. Availability is measured every 60 seconds by independent external synthetic probes across three geographic regions.

## SLA-2026 Sec. 2.2 · Service Credit Schedule and Claim Window
If Monthly Uptime for an Enterprise Tier customer drops below 99.95%, the customer is eligible for Service Credits applied against the next monthly invoice: a 10% monthly fee credit when uptime is between 99.50% and 99.94%; a 25% monthly fee credit when uptime is between 99.00% and 99.49%; and a 50% monthly fee credit when monthly uptime falls below 99.00%. To receive Service Credits, the customer must submit a written credit request to the support portal within thirty (30) calendar days after the end of the affected billing month, including timestamps and affected tenant IDs.

## SLA-2026 Sec. 3.1 · Incident Severity Levels and Response Times
Production incidents are classified into three severity tiers with strict initial response and update targets for Enterprise Tier customers. SEV-1 (Critical — complete service outage or active data integrity impact) requires an initial engineering response within fifteen (15) minutes, continuous 24x7 war-room mitigation, and customer status updates every thirty (30) minutes. SEV-2 (High — major feature degradation with no workaround) requires an initial response within one (1) hour and status updates every two (2) hours. SEV-3 (Medium — partial non-critical defect with workaround available) requires an initial response within four (4) business hours and daily updates until resolved.

## SLA-2026 Sec. 3.2 · Post-Incident Root Cause Analysis (RCA) Delivery
Following resolution of any SEV-1 or SEV-2 production incident, CloudPlatform must publish a preliminary incident summary within twenty-four (24) hours and deliver a formal Root Cause Analysis (RCA) report within five (5) business days. Every RCA report must include an exact UTC timeline, contributing technical root causes, blast-radius scope, and time-bound corrective action items with assigned engineering owners.

## SLA-2026 Sec. 4.1 · Disaster Recovery RPO, RTO, and Failover Drills
CloudPlatform maintains multi-region active-passive database replication and automated point-in-time recovery backups. The contractual Recovery Point Objective (RPO) is fifteen (15) minutes, ensuring no more than 15 minutes of committed transaction data can be lost during a regional failure. The contractual Recovery Time Objective (RTO) is four (4) hours for full production restoration in the secondary region. Engineering conducts full disaster recovery failover drills once every calendar quarter and shares executive drill attestation summaries with Enterprise customers on request.

## SLA-2026 Sec. 5.1 · Scheduled Maintenance Windows and Advance Notice
Routine infrastructure upgrades and database patching are executed during the designated maintenance window on Sundays between 00:00 UTC and 04:00 UTC. CloudPlatform must send email and status-page notifications at least seventy-two (72) hours before any scheduled maintenance that may cause brief service interruption. Emergency security patches addressing actively exploited zero-day vulnerabilities may be applied outside the standard window with immediate status-page disclosure.
