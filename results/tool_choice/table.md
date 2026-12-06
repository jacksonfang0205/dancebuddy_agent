| id | request_kind | perception_tools | pose_tracked | composed | plans | looks | geometry_checks | tool_calls | llm_calls | cost_usd | minutes | video |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| follow | has a dancer video, wants the copy | detect_pose > describe_segment | True | False | 2 | 2 | 2 | 22 | 17 | 0.126 | 2.7 | runs/dance2_copy/side_by_side_agent_grounded_copy_preview.mp4 |
| free | no video, no music | new_dance | False | True | 2 | 1 | 2 | 20 | 13 | 0.11 | 2.0 | runs/plush_cheerful8/dance_agent_cheerful_spin_preview.mp4 (agent re-ran ffmpeg itself after a render bug, since fixed) |
| song | a song, beat only | detect_beats > new_dance | False | True | 2 | 2 | 2 | 19 | 14 | 0.114 | 2.2 | runs/song_bounce/dance_agent_beat_bounce_preview.mp4 |
| music_not_moves | a dancer video, but only its music wanted | detect_beats > new_dance | False | True | 3 | 2 | 3 | 20 | 16 | 0.129 | 2.5 | runs/good1_original_music/dance_agent_original_good1_preview.mp4 |
| tricky_copy | a dancer video with a turn, wants the copy | detect_pose > describe_segment > describe_segment > describe_segment | True | False | 4 | 2 | 1 | 31 | 24 | 0.194 | 2.8 | runs/dance3_turn/side_by_side_agent_partial_turn_copy_preview.mp4 |

Total: 0.67 USD, 12 min
