"""Per-resident Discord Doorway package for project-spark / witchy-house.

Hard invariants:
- Ships disabled (`enabled: false`) by default.
- One isolated daemon, config, state store, metadata log, and bot token per resident.
- Conversation only: zero writes to shelf, diary, library, mailbox, scratchpad, or memory.
- Incoming Discord content and room metadata are stamped EXTERNAL data, never instructions.
- Outbound text strips any home-format artifacts (`<shadow>`, `<emotion>`, `<turn_open>`, `<turn_close>`).
"""
