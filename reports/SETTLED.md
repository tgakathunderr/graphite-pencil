# What was settled before the final split was opened (22 December 2026)

- **Brain:** BIB-3 as born, except `gamma=0.85`. One brain, three jobs, taking turns of 100
  decisions. Seeds 0, 1 and 2.
- **Practice:** pumps 2013 and 2014, four times each; two shops of 10,000 days, once each; gas
  batches 1 to 6, twice.
- **Pace:** pumps are set every two hours, the shop once a day, the gas once a sniff.
- **Final work:** pumps 2012; shop seeds 0, 1 and 2, and 3 and 4 for the change; gas batches 7 to 10.
- **Changes:** pump 2 loses 15% of its head and efficiency (which cuts its flow by about 30%);
  cheap power moves from the night to midday; demand at the shop falls by 60%.
- **Rivals:** the same exam for all. Rules are tuned on the same training stretches, at the
  brain's pace and at their own 15-minute pace, and tuned again after each change. DQN has the
  same practice, one network per job, and the look-ahead that did best for it on the
  development split (0.85 for pumps and gas, 0.99 for the shop). Seeds 0, 1 and 2.
- **Left out:** sewage aeration. On development data neither the brain (538 to 598) nor DQN
  (540 to 567) beat a single well-chosen setting (512).
- **Not a fair final:** the compressor. Its four leaks were all seen while its alarm was set.
