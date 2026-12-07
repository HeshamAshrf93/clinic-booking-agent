-- Demo data: the same three doctors and weekly schedule as v1. Safe to run twice.

INSERT INTO doctors (id, name_en, name_ar, specialty, fee_egp) VALUES
    (1, 'Dr. Mona Hassan', 'د. منى حسن',  'Dentistry',     400),
    (2, 'Dr. Karim Adel',  'د. كريم عادل', 'Physiotherapy', 350),
    (3, 'Dr. Sara Fathy',  'د. سارة فتحي', 'Dermatology',   500)
ON CONFLICT (id) DO NOTHING;

-- weekday: 0 = Monday ... 6 = Sunday. The clinic is closed on Friday (4).
INSERT INTO schedules (doctor_id, weekday, start_time, end_time, slot_minutes)
SELECT * FROM (VALUES
    -- Dentistry: Sat, Mon, Wed evenings
    (1, 5, TIME '16:00', TIME '21:00', 30), (1, 0, TIME '16:00', TIME '21:00', 30),
    (1, 2, TIME '16:00', TIME '21:00', 30),
    -- Physiotherapy: Sun, Tue, Thu, 45-minute sessions
    (2, 6, TIME '10:00', TIME '16:00', 45), (2, 1, TIME '10:00', TIME '16:00', 45),
    (2, 3, TIME '10:00', TIME '16:00', 45),
    -- Dermatology: Sat and Tue
    (3, 5, TIME '12:00', TIME '17:00', 20), (3, 1, TIME '17:00', TIME '21:00', 20)
) AS v(doctor_id, weekday, start_time, end_time, slot_minutes)
WHERE NOT EXISTS (SELECT 1 FROM schedules);
