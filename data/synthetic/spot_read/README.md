# Spot-read: check 100 synthetic test tickets by hand

`spot_read_sheet.csv` holds 100 tickets from the two synthetic test sets (50 each). For every row, fill in `category`, `sentiment` and `escalation` from the text alone. The intended labels are hidden on purpose: do not open `data/synthetic/*.jsonl` until you are done.

Your agreement with the intended labels becomes the label-noise rate reported next to every cross-domain result. Partial labeling is fine; label in order.

**sentiment** and **escalation**: same rules as the gold set, see [data/gold/README.md](../../gold/README.md). In short: `negative` for any problem, complaint, frustration or swearing; `neutral` for a plain question or request; `positive` for thanks or pleasure. Escalation `1` only for strong anger or profanity, a threat (cancel, dispute, review, legal), a manager demand, or a problem that keeps happening / already tried and failed.

**category**: type one of the 11 names below. The `domain` column says which product the ticket is about; the categories keep their Bitext meaning, mapped onto that product:

### Backup SaaS (synthetic)

A cloud backup and restore service for laptops, servers and small businesses: files are backed up online, and large restores or first backups can use a physical drive shipped by post.

| Category | Means |
| --- | --- |
| `ACCOUNT` | signing up, logging in, resetting a password, deleting or editing an account, switching between personal and business accounts, registration errors |
| `CANCEL` | fees or penalties for ending the backup plan early |
| `CONTACT` | reaching customer support or a human agent |
| `DELIVERY` | options and timing for receiving a restore (download or a restore drive by post) |
| `FEEDBACK` | complaints about the service or leaving a review |
| `INVOICE` | finding, checking or downloading invoices |
| `SUBSCRIPTION` | subscribing to or unsubscribing from the newsletter or service-status emails (not the backup plan itself) |
| `ORDER` | buying, changing, cancelling or tracking an order for a plan add-on, extra storage, or a seed or restore drive |
| `PAYMENT` | accepted payment methods and failed or declined payments |
| `REFUND` | refund policy, requesting a refund, tracking a refund |
| `SHIPPING` | setting or changing the address a seed or restore drive ships to |

### Payments app (synthetic)

A mobile payments and wallet app: users send money, pay merchants, link bank accounts and cards, and can order a physical debit card.

| Category | Means |
| --- | --- |
| `ACCOUNT` | signing up, identity verification and registration problems, PIN or password resets, closing, editing or switching accounts |
| `CANCEL` | fees for cancelling a premium plan or closing the account early |
| `CONTACT` | reaching customer support or a human agent |
| `DELIVERY` | options and timing for delivery of the physical debit card |
| `FEEDBACK` | complaints about the app or leaving a review |
| `INVOICE` | finding, checking or downloading statements and transaction receipts |
| `SUBSCRIPTION` | subscribing to or unsubscribing from the newsletter or promotional emails |
| `ORDER` | placing, changing, cancelling or tracking an order made with a merchant through the app |
| `PAYMENT` | linked payment methods (bank, card) and failed or declined payments |
| `REFUND` | refund policy, requesting a refund for a payment or purchase, tracking a refund |
| `SHIPPING` | setting or changing the address the physical card is shipped to |

## After labeling

Export back to `data/synthetic/spot_read/spot_read_sheet.csv` (same columns), then run:

```bash
uv run python -m supportsense.data.spot_read
```
