# SOC 2 Type II Security Controls & SAML 2.0 / SCIM Identity Policy

Source: Enterprise Trust Services Criteria Control Matrix (AICPA SOC 2 Type II — Security & Availability) and Identity Governance Standard v4.2.
Document ID: soc2_saml_controls

## SOC2-CC6.1 · SAML 2.0 SSO Enforcement and Phishing-Resistant MFA
All production tenant logins for Enterprise workspaces must authenticate through SAML 2.0 Single Sign-On (SSO) or OpenID Connect (OIDC) integrated with the customer's Identity Provider (IdP). SAML assertions must be digitally signed using SHA-256 or stronger cryptographic algorithms; unsigned assertions and SHA-1 signatures are rejected automatically. Administrative and privileged engineering accounts must additionally enforce phishing-resistant Multi-Factor Authentication (WebAuthn/FIDO2 hardware security keys or platform authenticators) and expire idle interactive web sessions after eight (8) hours.

## SOC2-CC6.2 · SCIM 2.0 Automated Provisioning and Deprovisioning SLAs
User lifecycle management integrates with customer identity directories through the SCIM 2.0 protocol so group memberships and role assignments synchronize automatically. When an employee leaves voluntarily, HR-triggered SCIM deprovisioning must revoke all application sessions, API tokens, and VPN access within four (4) hours of the separation timestamp. For involuntary terminations or suspected account compromise, identity administrators must trigger immediate account suspension and revoke active session tokens within fifteen (15) minutes.

## SOC2-CC6.3 · Role-Based Access Control and Quarterly Access Reviews
Access to production databases, cloud infrastructure, and customer support consoles follows the Principle of Least Privilege enforced via Role-Based Access Control (RBAC). Standing write access to production databases is prohibited; engineers must request time-bound just-in-time (JIT) elevation that automatically expires after four (4) hours and requires peer ticket approval. System owners must perform formal quarterly User Access Reviews (UAR) and sign off on all retained privileged entitlements within ten (10) business days of review kickoff.

## SOC2-CC6.6 · Encryption in Transit and at Rest with Key Rotation
All external and internal service-to-service network traffic must be encrypted in transit using TLS 1.3 (with TLS 1.2 permitted only for legacy webhook integrations using AEAD cipher suites). Customer databases, object storage buckets, and backup snapshots must be encrypted at rest using AES-256-GCM with customer-managed or envelope-encrypted Key Management Service (KMS) keys. Symmetric data-encryption master keys undergo automated cryptographic rotation at least once every twelve (12) months (365 days), with immediate out-of-band rotation triggered upon any suspected key exposure.

## SOC2-CC7.2 · Security Audit Logging and SIEM Retention Policy
All authentication events, SAML assertion validations, privilege escalations, API key creations, and configuration changes are streamed in real time to a centralized Security Information and Event Management (SIEM) platform. Audit logs are stored in immutable, append-only write-once storage to prevent tampering by privileged users. Security and access logs must remain searchable online in hot storage for at least three hundred sixty-five (365) days and archived in immutable cold storage for seven (7) years to satisfy SOC 2 Type II and enterprise audit requests.

## SOC2-CC8.1 · Change Management and Separation of Duties
Every change to production application code, infrastructure-as-code templates, or identity policies must pass through version-controlled pull requests linked to an approved tracking ticket. Production deployments require at least one independent peer code review from an engineer who is not the commit author, plus passing automated unit tests, static application security testing (SAST), and dependency vulnerability scans in CI. Separation of duties prevents any single developer from writing, approving, and deploying unreviewed code directly to production environments.
