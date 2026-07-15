# IT Security Policy

## 1. Password Policy

All employee accounts must use passwords that meet the following requirements:

- Minimum length: **12 characters**
- Must contain at least one uppercase letter, one lowercase letter, one number,
  and one special character (e.g. ! @ # $ % ^ & *)
- Must not contain the employee's name, username, or date of birth
- Must not reuse any of the last **10 passwords**

Passwords must be changed every **90 days**. The system will prompt for a change
5 days before expiry. Accounts that have not changed their password within the
required period will be locked and require IT helpdesk intervention to unlock.

Multi-factor authentication (MFA) is **mandatory** for all accounts with access to:
- Customer data
- Financial systems
- Administrative portals
- Remote access (VPN)

The approved MFA methods are: authenticator app (TOTP), hardware security key (FIDO2).
SMS-based OTP is **not approved** due to SIM-swap vulnerabilities.

## 2. Device Policy

Company-issued devices must be encrypted using BitLocker (Windows) or FileVault (macOS).
Encryption must be enabled within **48 hours** of device issuance.

Personal devices (BYOD) may access company email and the internal portal only.
BYOD devices must have an approved Mobile Device Management (MDM) profile installed.
BYOD devices must run an OS version no more than **2 major versions** behind current release.

All devices must have endpoint protection software installed and active.
The approved endpoint protection solutions are **CrowdStrike Falcon** and **Microsoft Defender**.
Unapproved endpoint protection software must not be installed alongside approved solutions.

Auto-lock must be configured to activate after no more than **5 minutes** of inactivity.
Screens must be locked when leaving the workstation unattended, even briefly.

## 3. Data Classification

All company data is classified into one of four tiers:

| Tier | Label | Examples | Handling |
|---|---|---|---|
| 1 | Public | Marketing materials, public docs | No restrictions |
| 2 | Internal | Policies, product roadmaps | Internal use only |
| 3 | Confidential | Customer data, financials | Encrypted at rest and in transit |
| 4 | Restricted | Credentials, legal docs | Strictly need-to-know, audit logged |

Tier 3 and Tier 4 data must not be stored on personal devices or unencrypted media.
Tier 4 data must not be emailed without explicit CISO approval in each instance.
Data must be labelled according to its classification when shared or stored.

## 4. Incident Reporting

Security incidents must be reported to the IT Security team within **1 hour** of discovery.
Report via: security@example.com or the IT helpdesk portal (priority: Critical).

A security incident includes but is not limited to:
- Suspected phishing or social engineering attack
- Malware or ransomware detection
- Unauthorised access to systems or data
- Loss or theft of a company device
- Accidental exposure of confidential data

Employees who fail to report a known security incident may face disciplinary action.
All reported incidents are investigated within **4 business hours**.

## 5. Acceptable Use

Company IT systems must only be used for legitimate business purposes.
Incidental personal use is permitted provided it does not:
- Consume excessive bandwidth or storage
- Involve illegal activity or content
- Compromise system security or performance

The following are strictly prohibited on company systems:
- Installation of unlicensed software
- Accessing, storing, or transmitting illegal content
- Attempting to bypass security controls
- Mining cryptocurrency

Violations of the acceptable use policy may result in immediate suspension of
IT access and disciplinary action up to and including dismissal.
