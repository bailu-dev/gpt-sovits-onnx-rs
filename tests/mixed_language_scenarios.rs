//! Run with `cargo test --test mixed_language_scenarios`. Set GSV_TEST_BUNDLE
//! to a model directory to run the same readings with G2PW, English G2P and BERT.
//! On Android, build with shared-ort-pool and point ORT_DYLIB_PATH at libonnxruntime.so.
#[cfg(target_os = "android")]
#[path = "../examples/android_ort/mod.rs"]
mod android_ort;

use gpt_sovits_onnx_rs::{
    LangId, TextProcessor, bert::BertModel, en::g2p_en::G2pEn, phoneme_finalize::phone_to_id,
    zh::g2pw::G2PW,
};
use std::{
    env,
    path::PathBuf,
    sync::{LazyLock, Mutex},
};

// Share the ONNX sessions so a parallel test run loads one copy of the bundle.
static PROCESSOR: LazyLock<Mutex<TextProcessor>> = LazyLock::new(|| {
    let bundle = env::var_os("GSV_TEST_BUNDLE").map(PathBuf::from);
    #[cfg(target_os = "android")]
    if bundle.is_some() {
        let library = env::var_os("ORT_DYLIB_PATH").unwrap_or_else(|| "libonnxruntime.so".into());
        android_ort::init(std::path::Path::new(&library)).unwrap();
    }
    let path = |name: &str| bundle.as_ref().map(|root| root.join(name));
    Mutex::new(
        TextProcessor::new(
            G2PW::new(path("g2pW.onnx")).unwrap(),
            G2pEn::new(path("g2p_en")).unwrap(),
            BertModel::new(path("bert.onnx")).unwrap(),
        )
        .unwrap(),
    )
});

// Each reading represents one expected synthesis chunk. Compare the words
// independently of spacing and use the phone sequence to check audible pauses,
// initials and language changes. Whole readings bypass the sentence splitter.
#[track_caller]
fn check(input: &str, readings: &[&str]) {
    let mut processor = PROCESSOR.lock().unwrap_or_else(|e| e.into_inner());
    let chunks = processor.get_phone_and_bert(input, LangId::Auto).unwrap();
    let labels: Vec<_> = chunks.iter().map(|c| c.0.as_str()).collect();
    assert_eq!(chunks.len(), readings.len(), "{input:?} yielded {labels:?}");
    let words = |s: &str| {
        s.chars()
            .filter(|c| c.is_alphanumeric())
            .collect::<String>()
    };
    for ((text, phones, bert), &reading) in chunks.iter().zip(readings) {
        assert_eq!(words(text), words(reading), "{input:?} yielded {text:?}");
        let (_, expected, _) = processor
            .get_phone_and_bert_whole(reading, LangId::Auto)
            .unwrap();
        assert_eq!(phones, &expected, "{text:?} should sound like {reading:?}");
        assert!(
            !phones.is_empty() && !phones.contains(&phone_to_id("UNK", "")),
            "{text:?}"
        );
        assert_eq!(bert.dim(), (phones.len(), 1024), "{text:?}");
        assert!(bert.iter().all(|v| v.is_finite()), "{text:?}");
        if env::var_os("GSV_TEST_BUNDLE").is_some()
            && text.contains(|c| ('\u{4e00}'..='\u{9fff}').contains(&c))
        {
            assert!(
                bert.iter().any(|&v| v != 0.0),
                "Missing Mandarin BERT features for {text:?}"
            );
        }
    }
}

mod daily_life {
    use super::check;

    #[test]
    fn bilingual_train_announcement() {
        check(
            "您的车票日期是2026/12/31，发车时间是08:05。Please arrive by 7:45 AM and use gate B09.",
            &[
                "您的车票日期是二零二六年十二月三十一日，发车时间是八点零五分。",
                "Please arrive by seven forty-five A M and use gate B zero nine.",
            ],
        );
    }

    #[test]
    fn checkout_total_and_cashback() {
        check(
            "购物车里有2件商品，合计1,299.50元。You saved 12.5% and earned $3.05 in credit.",
            &[
                "购物车里有两件商品，合计一千二百九十九点五零元。",
                "You saved twelve point five percent and earned three dollars and five cents in credit.",
            ],
        );
    }

    #[test]
    fn winter_run_and_meeting_point() {
        check(
            "清晨气温是-3°C，预计中午升到5℃。Meet us at the café after running 2.5km.",
            &[
                "清晨气温是零下三度，预计中午升到五度。",
                "Meet us at the cafe after running two point five kilometers.",
            ],
        );
    }

    #[test]
    fn pairing_instructions_across_line_breaks() {
        check(
            "請打開 Bluetooth，輸入配對碼：０４２-７１０。\r\nYour backup PIN is 0058.\n\n最后点击 Save Changes 保存设置。",
            &[
                "请打开 Bluetooth，输入配对码，",
                "零四二，七一零。",
                "Your backup PIN is zero zero five eight.",
                "最后点击 Save Changes 保存设置。",
            ],
        );
    }

    #[test]
    fn long_hotel_check_in_keeps_every_instruction() {
        check(
            concat!(
                "到达酒店后请先把护照交给前台工作人员，",
                "打开手机上的 Booking Details 页面核对入住日期，",
                "确认订单上的姓名和护照上的英文拼写完全一致，",
                "Please enter the code A007 and press the green button，",
                "等到屏幕上出现 Welcome back 的时候再取出房卡，",
                "最后请在明天早上07:30到餐厅门口集合。"
            ),
            &[
                "到达酒店后请先把护照交给前台工作人员，打开手机上的 Booking Details 页面核对入住日期，确认订单上的姓名和护照上的英文拼写完全一致，",
                "Please enter the code A zero zero seven and press the green button，等到屏幕上出现 Welcome back 的时候再取出房卡，最后请在明天早上七点半到餐厅门口集合。",
            ],
        );
    }
}

mod development {
    use super::check;

    #[test]
    fn release_versions_and_latency() {
        check(
            "系统从v2.0.9升级到v2.1.03后，第2次调用API只花了12.50ms。Run the 3rd test on Windows 11.",
            &[
                "系统从v two point zero point nine升级到v two point one point zero three后，第二次调用A P I只花了十二点五零毫秒。",
                "Run the third test on Windows eleven.",
            ],
        );
    }

    #[test]
    fn build_languages_and_teams() {
        check(
            "新版工具支持C++和C#，由R&D团队维护。Our IT team in the U.S. uses AI to test it.",
            &[
                "新版工具支持C plus plus和C sharp，由R and D团队维护。",
                "Our I T team in the U S uses A I to test it.",
            ],
        );
    }

    #[test]
    fn staging_endpoint_preserves_path_and_query() {
        check(
            "请打开https://api.example.com:8080/v2/status?id=007&lang=en。Then check the HTTP response.",
            &[
                "请打开H T T P S colon double slash A P I dot example dot com colon eight zero eight zero slash V two slash status question mark I D equals zero zero seven ampersand lang equals E N。",
                "Then check the H T T P response.",
            ],
        );
    }

    #[test]
    fn bug_report_with_mail_alias_and_device_id() {
        check(
            "请把错误日志发给help_desk+2@example.org。Include the IMEI number 490154203237518.",
            &[
                "请把错误日志发给help underscore desk plus two at example dot org。",
                "Include the I M E I number four nine zero, one five four, two zero three, two three seven, five one eight.",
            ],
        );
    }

    #[test]
    fn model_names_and_request_budget() {
        check(
            "请用OpenAI的API测试ChatGPT和GPT-4。Keep the 1st request under 250ms and the 2nd under 1s.",
            &[
                "请用Open A I的A P I测试Chat G P T和G P T four。",
                "Keep the first request under two hundred fifty milliseconds and the second under one second.",
            ],
        );
    }
}

mod mathematics {
    use super::check;

    #[test]
    fn fractions_and_division_in_the_same_lesson() {
        check(
            "请先计算3/8+5/8=1，再算18/3=6。In English, 1/2 + 1/4 = 3/4.",
            &[
                "请先计算八分之三加八分之五等于一，再算十八除以三等于六。",
                "In English, one half plus one quarter equals three quarters.",
            ],
        );
    }

    #[test]
    fn grouped_thousands_and_signed_decimals() {
        check(
            "核对金额，1,200-350=850。Now verify -2.50 × 4 = -10.",
            &[
                "核对金额，一千二百减三百五十等于八百五十。",
                "Now verify negative two point five zero times four equals negative ten.",
            ],
        );
    }

    #[test]
    fn negative_exponent_and_full_width_power() {
        check(
            "请核对２＾５＝３２。Then compare 10^-3 = 0.001 and 2**3 = 8.",
            &[
                "请核对二的五次方等于三十二。",
                "Then compare ten to the power of negative three equals zero point zero zero one and two cubed equals eight.",
            ],
        );
    }

    #[test]
    fn compound_inequality_and_linear_constraint() {
        check(
            "我们要求0≤x<10。Find all values where 2x + 3 >= 9.",
            &[
                "我们要求零小于等于X小于十。",
                "Find all values where two X plus three is greater than or equal to nine.",
            ],
        );
    }

    #[test]
    fn parentheses_roots_and_implicit_multiplication() {
        check(
            "第一步计算3(2+4)=18。Next, √81 ÷ 3 = 3.",
            &[
                "第一步计算三乘以左括号二加四右括号等于十八。",
                "Next, square root of eighty-one divided by three equals three.",
            ],
        );
    }
}

mod markdown {
    use super::check;

    #[test]
    fn heading_bold_text_and_inline_version() {
        check(
            "## 更新说明\n\n**版本** `v2.3.1` 已经发布。\nRead the **release notes** before installing.",
            &[
                "更新说明。",
                "版本v two point three point one已经发布。",
                "Read the release notes before installing.",
            ],
        );
    }

    #[test]
    fn bulleted_bilingual_installation_guide() {
        check(
            "* 打开 **Settings** 页面。\n* Select `Bluetooth` and enter PIN 0186.\n* 点击 **Save Changes** 完成设置。",
            &[
                "打开 Settings 页面。",
                "Select Bluetooth and enter PIN zero one eight six.",
                "点击 Save Changes 完成设置。",
            ],
        );
    }

    #[test]
    fn inline_equation_and_literal_code() {
        check(
            "### 计算示例\n使用 `2^4=16` 验证结果。\nThe expression `3/4 + 1/4 = 1` is exact.",
            &[
                "计算示例。",
                "使用二的四次方等于十六验证结果。",
                "The expression three quarters plus one quarter equals one is exact.",
            ],
        );
    }

    #[test]
    fn fenced_shell_commands_keep_command_order() {
        check(
            "先执行以下命令。\n```\ncargo test\ncargo build\n```\n然后检查 **build log** 中的结果。",
            &[
                "先执行以下命令。",
                "cargo test.",
                "cargo build.",
                "然后检查 build log 中的结果。",
            ],
        );
    }

    #[test]
    fn link_label_destination_and_following_paragraph() {
        check(
            "请阅读[安装指南](https://example.com/setup)。\n\nFor help, contact `team+7@example.org`.",
            &[
                "请阅读安装指南(H T T P S colon double slash example dot com slash setup)。",
                "For help, contact team plus seven at example dot org.",
            ],
        );
    }
}

mod physics {
    use super::check;

    #[test]
    fn mass_energy_equivalence_and_mass_units() {
        check(
            "质能关系式是E=mc²。The first sample weighs 1kg and the second weighs 2.5kg.",
            &[
                "质能关系式是E等于M C的二次方。",
                "The first sample weighs one kilogram and the second weighs two point five kilograms.",
            ],
        );
    }

    #[test]
    fn oscillator_frequency_and_period() {
        check(
            "信号频率是2.5kHz，周期是0.4ms。At 1kHz the period is 1ms.",
            &[
                "信号频率是二点五千赫兹，周期是零点四毫秒。",
                "At one kilohertz the period is one millisecond.",
            ],
        );
    }

    #[test]
    fn thermal_cycle_with_signed_endpoints() {
        check(
            "将样品从-12.5℃加热到25°C，保持30秒。The temperature rose by 37.5°C.",
            &[
                "将样品从零下十二点五度加热到二十五度，保持三十秒。",
                "The temperature rose by thirty-seven point five degrees Celsius.",
            ],
        );
    }

    #[test]
    fn area_volume_and_radius_squared() {
        check(
            "实验室面积是24m²，体积是72m³。For the circular plate, A=πr².",
            &[
                "实验室面积是二十四平方米，体积是七十二立方米。",
                "For the circular plate, A equals pi R squared.",
            ],
        );
    }

    #[test]
    fn distance_time_and_average_speed() {
        check(
            "小车在4秒内移动了12米，计算12 ÷ 4 = 3。The average speed is 3m/s.",
            &[
                "小车在四秒内移动了十二米，计算十二除以四等于三。",
                "The average speed is three meters per second.",
            ],
        );
    }
}

mod computer_science {
    use super::check;

    #[test]
    fn binary_search_halves_the_search_space() {
        check(
            "二分查找的范围从1,024个元素缩小到512个。After ten steps, 2^10 = 1,024.",
            &[
                "二分查找的范围从一千零二十四个元素缩小到五百一十二个。",
                "After ten steps, two to the power of ten equals one thousand twenty-four.",
            ],
        );
    }

    #[test]
    fn memory_hierarchy_and_bus_bandwidth() {
        check(
            "这台电脑有32GB内存，缓存容量为8MB。The bus moves 512MB/s at peak load.",
            &[
                "这台电脑有三十二G B内存，缓存容量为八M B。",
                "The bus moves five hundred twelve megabytes per second at peak load.",
            ],
        );
    }

    #[test]
    fn network_link_rate_and_packet_loss() {
        check(
            "网络延迟是12.5ms，丢包率是0.25%。The link runs at 1Gbps with a minimum rate of 800Mbps.",
            &[
                "网络延迟是十二点五毫秒，丢包率是百分之零点二五。",
                "The link runs at one gigabit per second with a minimum rate of eight hundred megabits per second.",
            ],
        );
    }

    #[test]
    fn parallel_workers_and_cpu_utilization() {
        check(
            "调度器把64个任务分给8个线程，CPU占用率达到87.5%。With equal shares, 64 / 8 = 8 tasks per worker.",
            &[
                "调度器把六十四个任务分给八个线程，C P U占用率达到百分之八十七点五。",
                "With equal shares, sixty-four divided by eight equals eight tasks per worker.",
            ],
        );
    }

    #[test]
    fn display_resolution_and_frame_budget() {
        check(
            "渲染器在4K模式下输出60fps，GPU占用率为75%。The frame budget is about 16.67ms.",
            &[
                "渲染器在four K模式下输出六十帧，G P U占用率为百分之七十五。",
                "The frame budget is about sixteen point six seven milliseconds.",
            ],
        );
    }
}

mod medicine {
    use super::check;

    #[test]
    fn radiology_appointment_and_check_in() {
        check(
            "您的MRI预约时间是2027/03/08上午09:05，请到第3层报到。Check in at desk B07 by 8:45 AM.",
            &[
                "您的M R I预约时间是二零二七年三月八日上午九点零五分，请到第三层报到。",
                "Check in at desk B zero seven by eight forty-five A M.",
            ],
        );
    }

    #[test]
    fn monitor_log_with_seconds_and_temperature() {
        check(
            "护士在14:06:09记录了体温36.8°C，随后打开 Vital Signs 页面。The monitor showed 72 beats per minute.",
            &[
                "护士在十四点零六分零九秒记录了体温三十六点八度，随后打开 Vital Signs 页面。",
                "The monitor showed seventy-two beats per minute.",
            ],
        );
    }

    #[test]
    fn cardiology_recording_and_sample_rate() {
        check(
            "心电图报告中有12条曲线，请放大第2条。The ECG recording lasts 30s at a sample rate of 500Hz.",
            &[
                "心电图报告中有十二条曲线，请放大第二条。",
                "The E C G recording lasts thirty seconds at a sample rate of five hundred hertz.",
            ],
        );
    }

    #[test]
    fn ultrasound_measurements_in_two_units() {
        check(
            "超声报告第4页标注的长度是1.25cm，宽度是8mm。The longer measurement is 12.5mm on the 2nd image.",
            &[
                "超声报告第四页标注的长度是一点二五厘米，宽度是八毫米。",
                "The longer measurement is twelve point five millimeters on the second image.",
            ],
        );
    }

    #[test]
    fn hospital_portal_and_access_code() {
        check(
            "請開啟 Patient Portal，輸入驗證碼：０８３-５１９。\nThe PDF report has 3 pages and a file size of 1.5MB.",
            &[
                "请开启 Patient Portal，输入验证码，",
                "零八三，五一九。",
                "The P D F report has three pages and a file size of one point five megabytes.",
            ],
        );
    }

    #[test]
    fn clinic_survey_completion_rate() {
        check(
            "门诊调查发出240份问卷，收到210份，回收率为87.5%。The 1st page lists 30 missing responses.",
            &[
                "门诊调查发出二百四十份问卷，收到二百一十份，回收率为百分之八十七点五。",
                "The first page lists thirty missing responses.",
            ],
        );
    }
}

mod geography {
    use super::check;

    #[test]
    fn gps_coordinates_with_decimal_precision() {
        check(
            "地图上的GPS标记位于北纬25.03度，东经121.56度。The trail starts 1.2km east of point A03.",
            &[
                "地图上的G P S标记位于北纬二十五点零三度，东经一百二十一点五六度。",
                "The trail starts one point two kilometers east of point A zero three.",
            ],
        );
    }

    #[test]
    fn mountain_pass_and_elevation_gain() {
        check(
            "山脚海拔是1,250米，山口海拔是2,080米。Over 6.5km the trail climbs 830m.",
            &[
                "山脚海拔是一千二百五十米，山口海拔是二千零八十米。",
                "Over six point five kilometers the trail climbs eight hundred thirty meters.",
            ],
        );
    }

    #[test]
    fn cartographic_scale_and_ground_distance() {
        check(
            "这张地图的比例尺是1:50000，河流在图上长6cm。The actual distance is 3km from bridge to bridge.",
            &[
                "这张地图的比例尺是一比五万，河流在图上长六厘米。",
                "The actual distance is three kilometers from bridge to bridge.",
            ],
        );
    }

    #[test]
    fn island_ferry_crosses_midnight() {
        check(
            "渡轮在12月31日23:30从西岛出发，航程为42km。Arrival at East Bay is at 12:15 AM on January 1st.",
            &[
                "渡轮在十二月三十一日二十三点半从西岛出发，航程为四十二千米。",
                "Arrival at East Bay is at twelve fifteen A M on January first.",
            ],
        );
    }

    #[test]
    fn polar_weather_station_and_wind_speed() {
        check(
            "北极圈内的气象站在06:00测得气温为-18.5℃。At station C04 the wind speed reached 12.5m/s.",
            &[
                "北极圈内的气象站在六点测得气温为零下十八点五度。",
                "At station C zero four the wind speed reached twelve point five meters per second.",
            ],
        );
    }

    #[test]
    fn watershed_land_cover_and_map_layers() {
        check(
            "打开 Land Cover 图层，森林占流域面积的62.5%，湿地占12.5%。The remaining 1/4 is farmland.",
            &[
                "打开 Land Cover 图层，森林占流域面积的百分之六十二点五，湿地占百分之十二点五。",
                "The remaining one quarter is farmland.",
            ],
        );
    }
}

mod history {
    use super::check;

    #[test]
    fn moon_landing_date_and_mission_number() {
        check(
            "展览用1969/07/20的报纸介绍 Apollo 11 登月任务。Listen to the 1st audio clip, then open archive A011.",
            &[
                "展览用一九六九年七月二十日的报纸介绍 Apollo eleven 登月任务。",
                "Listen to the first audio clip, then open archive A zero one one.",
            ],
        );
    }

    #[test]
    fn century_labels_and_edition_numbers() {
        check(
            "这本书的第1版印于1898年，第2版印于1905年。Compare the 19th century cover with the 20th century edition.",
            &[
                "这本书的第一版印于一八九八年，第二版印于一九零五年。",
                "Compare the nineteenth century cover with the twentieth century edition.",
            ],
        );
    }

    #[test]
    fn ancient_timeline_and_gallery_stops() {
        check(
            "时间轴从公元前221年延伸到公元前206年，请打开第3段解说。The 2nd stop is in gallery B02.",
            &[
                "时间轴从公元前二百二十一年延伸到公元前二百零六年，请打开第三段解说。",
                "The second stop is in gallery B zero two.",
            ],
        );
    }

    #[test]
    fn newspaper_dates_and_digitized_pages() {
        check(
            "档案馆保存了1912-01-01和1912-01-02的报纸。\nThe PDF contains 48 pages, including 2 maps.",
            &[
                "档案馆保存了一九一二年一月一日和一九一二年一月二日的报纸。",
                "The P D F contains forty-eight pages, including two maps.",
            ],
        );
    }

    #[test]
    fn oral_history_timestamp_and_reel_label() {
        check(
            "口述历史录音在00:12:05提到了旧火车站，请对照第8页的地图。Reel R007 includes 3 interviews from the same town.",
            &[
                "口述历史录音在零点十二分零五秒提到了旧火车站，请对照第八页的地图。",
                "Reel R zero zero seven includes three interviews from the same town.",
            ],
        );
    }

    #[test]
    fn archive_transcript_and_dotted_initials() {
        check(
            "## 历史档案\n这封信写于1945年，原件共有4页。\nThe U.S. archive lists it under ID H045.",
            &[
                "历史档案。",
                "这封信写于一九四五年，原件共有四页。",
                "The U S archive lists it under I D H zero four five.",
            ],
        );
    }
}

mod culture {
    use super::check;

    #[test]
    fn festival_program_and_evening_performance() {
        check(
            "## 藝術節節目表\n第２場演出從１９:３０開始，地點是 Main Hall。\nDoors open at 7:05 PM for ticket holders in row C08.",
            &[
                "艺术节节目表。",
                "第二场演出从十九点半开始，地点是 Main Hall。",
                "Doors open at seven oh five P M for ticket holders in row C zero eight.",
            ],
        );
    }

    #[test]
    fn bilingual_exhibition_and_audio_guide() {
        check(
            "请在第5展厅打开 Audio Guide，选择第12幅画的英文解说。Track A012 lasts 90s and includes a short interview.",
            &[
                "请在第五展厅打开 Audio Guide，选择第十二幅画的英文解说。",
                "Track A zero one two lasts ninety seconds and includes a short interview.",
            ],
        );
    }

    #[test]
    fn opera_livestream_and_subtitle_delay() {
        check(
            "今晚的京剧直播采用4K画质，每秒播放30帧。The English subtitles appear 0.25s late, a delay of 250ms.",
            &[
                "今晚的京剧直播采用four K画质，每秒播放三十帧。",
                "The English subtitles appear zero point two five seconds late, a delay of two hundred fifty milliseconds.",
            ],
        );
    }

    #[test]
    fn poetry_reading_and_accented_venue() {
        check(
            "在 Café Lumière 举办的双语诗歌朗读会有6位诗人参加。The 3rd reader will perform 2 poems in French.",
            &[
                "在 Cafe Lumiere 举办的双语诗歌朗读会有六位诗人参加。",
                "The third reader will perform two poems in French.",
            ],
        );
    }

    #[test]
    fn orchestra_tuning_and_rehearsal_cues() {
        check(
            "乐团把标准音设为440Hz，请从第16小节开始排练。The 1st violin enters after 4 beats at bar 17.",
            &[
                "乐团把标准音设为四百四十赫兹，请从第十六小节开始排练。",
                "The first violin enters after four beats at bar seventeen.",
            ],
        );
    }

    #[test]
    fn theater_booking_and_student_discount() {
        check(
            "请在 Box Office 出示学生证，原价每张120元，学生票优惠25%。With the discount, 2 tickets cost 180 yuan.",
            &[
                "请在 Box Office 出示学生证，原价每张一百二十元，学生票优惠百分之二十五。",
                "With the discount, two tickets cost one hundred eighty yuan.",
            ],
        );
    }
}

mod biology {
    use super::check;

    #[test]
    fn bird_migration_and_tracking_tags() {
        check(
            "研究人员用GPS追踪了24只候鸟，其中18只飞过海峡。Bird B017 traveled 320km in 8 hours.",
            &[
                "研究人员用G P S追踪了二十四只候鸟，其中十八只飞过海峡。",
                "Bird B zero one seven traveled three hundred twenty kilometers in eight hours.",
            ],
        );
    }

    #[test]
    fn herbarium_catalog_and_species_name() {
        check(
            "植物标本馆的第6页收录了12份银杏标本。Entry G009 lists Ginkgo biloba with a leaf width of 8.5cm.",
            &[
                "植物标本馆的第六页收录了十二份银杏标本。",
                "Entry G zero zero nine lists Ginkgo biloba with a leaf width of eight point five centimeters.",
            ],
        );
    }

    #[test]
    fn dna_and_rna_diagram_labels() {
        // The dictionary gives the N in DNA secondary stress. Spelling D.N.A.
        // separately gives each letter primary stress.
        let mut english = super::G2pEn::new(None::<&str>).unwrap();
        assert_eq!(english.g2p("DNA").unwrap(), ["D", "IY1", "EH2", "N", "EY1"]);
        check(
            "生物课第3章用2幅图比较DNA和RNA。The 1st diagram shows D.N.A., and the 2nd shows RNA.",
            &[
                "生物课第三章用两幅图比较DNA和R N A。",
                "The first diagram shows D N A, and the second shows R N A.",
            ],
        );
    }

    #[test]
    fn coral_reef_survey_and_fractional_cover() {
        check(
            "潜水员在水深12米处拍摄了80张照片，其中3/4可以看到珊瑚。The survey covers 60 images from reef A02.",
            &[
                "潜水员在水深十二米处拍摄了八十张照片，其中四分之三可以看到珊瑚。",
                "The survey covers sixty images from reef A zero two.",
            ],
        );
    }

    #[test]
    fn forest_canopy_height_and_growth() {
        check(
            "森林调查记录显示，这棵树从2020年的4.5m长到2025年的7m。The average annual increase was 0.5m over 5 years.",
            &[
                "森林调查记录显示，这棵树从二零二零年的四点五米长到二零二五年的七米。",
                "The average annual increase was zero point five meters over five years.",
            ],
        );
    }

    #[test]
    fn whale_song_frequency_and_playback() {
        check(
            "鲸歌录音的主频是120Hz，请在 Sound Map 页面选择第4段。At half speed, playback takes 30s instead of 15s and the tone drops to 60Hz.",
            &[
                "鲸歌录音的主频是一百二十赫兹，请在 Sound Map 页面选择第四段。",
                "At half speed, playback takes thirty seconds instead of fifteen seconds and the tone drops to sixty hertz.",
            ],
        );
    }
}

mod mixed_boundaries {
    use super::check;

    #[test]
    fn version_suffixes_survive_counter_like_verbs() {
        check(
            "软件从v2.5升级到V3.0.04，固件从SDK1.2.3升级到SDK1.3.0。",
            &[
                "软件从v two point five升级到V three point zero point zero four，固件从S D K one point two point three升级到S D K one point three point zero。",
            ],
        );
    }

    #[test]
    fn single_version_numbers_before_verbs_and_measures() {
        check(
            "电脑从 Windows 10升级到 Windows 11，应用从v2升级到v3。请另外准备2升水和PDF2份。",
            &[
                "电脑从 Windows ten升级到 Windows eleven，应用从v two升级到v three。",
                "请另外准备两升水和P D F两份。",
            ],
        );
    }

    #[test]
    fn quantities_after_english_labels_keep_their_counters() {
        check(
            "今天收到PDF210份和DVD120套，还要打印300多册。Please check batch A007.",
            &[
                "今天收到P D F二百一十份和DVD一百二十套，还要打印三百多册。",
                "Please check batch A zero zero seven.",
            ],
        );
    }

    #[test]
    fn codes_and_quantities_keep_distinct_readings() {
        check(
            "收到的验证码是210，订单包含210份资料和210本书。Your PIN is 0210.",
            &[
                "收到的验证码是二一零，订单包含二百一十份资料和二百一十本书。",
                "Your PIN is zero two one zero.",
            ],
        );
    }

    #[test]
    fn dotted_initials_before_punctuation_and_sentence_endings() {
        check(
            "报告对比了D.N.A.、R.N.A.和蛋白质。We reviewed the U.S. data. The next topic is D.N.A. Then we finish.",
            &[
                "报告对比了D N A、R N A和蛋白质。",
                "We reviewed the U S data.",
                "The next topic is D N A.",
                "Then we finish.",
            ],
        );
    }

    #[test]
    fn dates_units_and_decimal_versions_can_share_a_line() {
        check(
            "发布日期是2026.11.09，程序从v1.2升级到v1.3，启动耗时1.25s。Upload 2.5MB.",
            &[
                "发布日期是二零二六年十一月九日，程序从v one point two升级到v one point three，启动耗时一点二五秒。",
                "Upload two point five megabytes.",
            ],
        );
    }
}

mod conversational_readings {
    use super::{LangId, PROCESSOR, check, phone_to_id};

    // Compare explicit phone IDs. Feeding the same spelling through the model
    // twice would accept the same wrong polyphonic reading both times.
    #[test]
    fn hui_in_duration_phrases_and_kuai_in_accounting() {
        let mut processor = PROCESSOR.lock().unwrap_or_else(|e| e.into_inner());
        let mut expect = |input: &str, sounds: &str| {
            let chunks = processor.get_phone_and_bert(input, LangId::Auto).unwrap();
            let phones = sounds
                .split_whitespace()
                .map(|s| phone_to_id(s, input))
                .collect::<Vec<_>>();
            assert!(!phones.contains(&phone_to_id("UNK", "")));
            assert!(
                chunks
                    .iter()
                    .any(|c| c.1.windows(phones.len()).any(|p| p == phones)),
                "{input}: expected {sounds}"
            );
        };
        for phrase in [
            "坐一会儿",
            "等一会儿",
            "休息一会儿",
            "再睡一会儿",
            "聊一会儿",
            "玩一会儿",
            "过一会儿",
            "待一会儿",
            "走一会儿",
            "听一会儿",
            "看一会儿",
            "请稍等一会儿",
            "一会儿见",
            "一会儿再说",
            "一会儿就到",
            "一会儿就好",
            "我们找个长椅坐一会儿吧。",
            "坐一会儿再一起回家。",
        ] {
            expect(phrase, "y i2 h ui4 EE er4");
        }
        for phrase in ["等一小会儿。", "休息一大会儿。", "他说过会儿就来。"] {
            expect(phrase, "h ui4 EE er4");
        }
        for phrase in [
            "干一下吧。",
            "干一件事。",
            "先干一会儿活。",
            "他干了一天的活。",
        ] {
            expect(phrase, "g an4");
        }
        for phrase in ["衣服干了。", "擦干脸上的汗。", "房间很干净。"] {
            expect(phrase, "g an1");
        }
        expect("请找会计核对账单。", "k uai4 j i4");
        expect("今天下午开会。", "k ai1 h ui4");
        expect("不一会儿就好了。", "h ui4 EE er4");
    }

    #[test]
    fn dates_followed_by_clocks_keep_day_and_hour_separate() {
        for input in [
            "2026-12-20 07:05",
            "2026/12/20 07:05",
            "２０２６／１２／２０　０７：０５",
        ] {
            check(
                &format!("请在 {input} 提醒我吃早饭。"),
                &["请在二零二六年十二月二十日七点零五分提醒我吃早饭。"],
            );
        }
        check(
            "请在2026/1/2 08:30开会。",
            &["请在二零二六年一月二日八点半开会。"],
        );
    }

    #[test]
    fn qualified_ranges_preserve_units_signs_and_arithmetic() {
        for (input, spoken) in [
            ("湿度 60%-80%。", "湿度百分之六十到百分之八十。"),
            ("温度 20-25°C。", "温度二十到二十五摄氏度。"),
            ("明天-10°C~-3°C。", "明天零下十到零下三摄氏度。"),
            (
                "今明两天 15～23°C，湿度 60%-80%。",
                "今明两天十五到二十三摄氏度，湿度百分之六十到百分之八十。",
            ),
            (
                "请计算 60% - 20% = 40%。",
                "请计算百分之六十减百分之二十等于百分之四十。",
            ),
            ("请计算20-5=15。", "请计算二十减五等于十五。"),
            (
                "The temperature is 20-25°C.",
                "The temperature is twenty to twenty-five degrees Celsius.",
            ),
            (
                "Set humidity to 60%-80%.",
                "Set humidity to sixty percent to eighty percent.",
            ),
        ] {
            check(input, &[spoken]);
        }
    }

    #[test]
    fn meeting_ids_and_endpoints_preserve_digit_groups() {
        check("会议号 012-003。", &["会议号零一二，零零三。"]);
        check(
            "早上9:05到10:30开会，会议号是 012-003。",
            &["。早上九点零五分到十点半开会，会议号是零一二，零零三。"],
        );
        check(
            "访问 192.168.1.1:8080。",
            &["访问一九二点一六八点一点一，端口八零八零。"],
        );
        check(
            "Connect to 192.168.1.1:8080.",
            &[
                "Connect to one nine two dot one six eight dot one dot one, port eight zero eight zero.",
            ],
        );
    }

    #[test]
    fn compact_units_follow_local_language() {
        check("预计还能用 1h 20min。", &["预计还能用一小时二十分钟。"]);
        check(
            "电压为3.3V，电流500mA。",
            &["电压为三点三伏特，电流五百毫安。"],
        );
        check("电压 5V，电流 2A。", &["电压五伏特，电流两安培。"]);
        check("车速是 80km/h。", &["车速是每小时八十千米。"]);
        check("风速为 3m/s。", &["风速为每秒三米。"]);
        check("预计需要 20-30 分钟。", &["预计需要二十到三十分钟。"]);
        check("Meet in 1h 20min.", &["Meet in one hour twenty minutes."]);
    }

    #[test]
    fn marked_pauses_keep_the_surrounding_phone_features() {
        let mut processor = PROCESSOR.lock().unwrap_or_else(|e| e.into_inner());
        let comma = phone_to_id(",", "");
        for (input, expected) in [
            ("你好，今天^再见。", &[(2, "SP3")][..]),
            ("你好^今天，再见。", &[(1, "SP3")]),
            ("你好，今天￥再见。", &[(2, "SP2")]),
            ("你好，今天^辛苦了，明天￥再见。", &[(2, "SP3"), (4, "SP2")]),
            ("早上好^请喝茶。", &[(1, "SP3")]),
            ("请休息￥再出发。", &[(1, "SP2")]),
            ("请确认1,234元^再付款。", &[(1, "SP3")]),
            ("请打开 Save Changes^然后确认。", &[(2, "SP3")]),
        ] {
            let (_, base, features) = processor
                .get_phone_and_bert_whole(&input.replace(['^', '￥'], ","), LangId::Auto)
                .unwrap();
            let (_, phones, bert) = processor
                .get_phone_and_bert_whole(input, LangId::Auto)
                .unwrap();
            assert_eq!(phones.len(), base.len() + expected.len(), "{input}");
            assert_eq!(bert.nrows(), phones.len());
            let mut added = 0;
            let mut commas = 0;
            for (i, &phone) in base.iter().enumerate() {
                assert_eq!(phones[i + added], phone, "{input} phone {i}");
                assert_eq!(bert.row(i + added), features.row(i), "{input} row {i}");
                if phone == comma {
                    commas += 1;
                    if let Some(&(ordinal, symbol)) = expected.get(added)
                        && commas == ordinal
                    {
                        added += 1;
                        assert_eq!(phones[i + added], phone_to_id(symbol, ""), "{input}");
                        assert!(bert.row(i + added).iter().all(|&x| x == 0.), "{input}");
                    }
                }
            }
            assert_eq!(added, expected.len(), "{input}");
        }
    }
}
