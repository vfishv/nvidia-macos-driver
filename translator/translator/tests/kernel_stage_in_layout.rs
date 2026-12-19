//! A compute pipeline's `[[stage_in]]` attributes are read from the buffer by the stride, offset and format of its stage-input
//! descriptor. The translator used to read each member as an array of its own type at its natural size, so a float3 attribute
//! in a 12-byte stride came out misaligned from the second element on (189 of 192 components wrong in a copy test), and a
//! struct with several attributes needed one buffer per member instead of the one the application bound.
use metal2vulkan::passes::{
    KernelStageIn, StageInAttribute, StageInFormat, StageInLayout, StageInStep, Stage, TransformOptions,
};
use metal2vulkan::{disassemble, translate_native_no_retry_constructed_with_options};

const KERNEL: &str = include_str!("fixtures/gl/kernel_stage_in_three_attributes.ll");

fn layout(stride: u32, offsets: [u32; 3]) -> KernelStageIn {
    let mut s = KernelStageIn::default();
    s.attributes[0] = Some(StageInAttribute { attribute: 0, buffer_index: 1, offset: offsets[0], format: StageInFormat::Float3 });
    s.attributes[1] = Some(StageInAttribute { attribute: 1, buffer_index: 1, offset: offsets[1], format: StageInFormat::UChar4Normalized });
    s.attributes[2] = Some(StageInAttribute { attribute: 2, buffer_index: 1, offset: offsets[2], format: StageInFormat::Float2 });
    s.layouts[0] = Some(StageInLayout { buffer_index: 1, stride, step: StageInStep::GridX, rate: 1 });
    s
}

fn translate(stage_in: KernelStageIn) -> Result<Vec<u8>, String> {
    translate_native_no_retry_constructed_with_options(
        KERNEL,
        Stage::Kernel,
        TransformOptions { kernel_stage_in: stage_in, ..TransformOptions::default() },
    )
}

fn spirv_val(spv: &[u8]) {
    let out = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.2", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .and_then(|mut c| {
            use std::io::Write;
            c.stdin.take().unwrap().write_all(spv)?;
            c.wait_with_output()
        });
    if let Ok(out) = out {
        assert!(out.status.success(), "spirv-val: {}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    }
}

#[test]
fn three_attributes_in_one_24_byte_stride_are_read_from_one_buffer_by_the_descriptor() {
    let spv = translate(layout(24, [0, 12, 16])).unwrap_or_else(|e| panic!("the layout must translate: {e}"));
    let asm = disassemble(&spv).expect("disassemble");
    // the kernel's own output array, and one runtime array of 32-bit words for all three attributes
    assert_eq!(asm.matches("OpTypeRuntimeArray").count(), 2, "{asm}");
    assert!(asm.lines().any(|l| l.trim_end().ends_with("OpConstant  %7  6") || l.contains("OpIMul") && asm.contains("  6\n")), "the element stride is six words:\n{asm}");
    // 3 + 1 + 2 words are loaded, and the packed bytes are unpacked as unorm
    assert!(asm.contains("UnpackUnorm4x8"), "{asm}");
    assert!(asm.matches("OpAccessChain").count() >= 6, "{asm}");
    spirv_val(&spv);
}

#[test]
fn a_12_byte_stride_changes_the_element_step_and_nothing_else() {
    let wide = translate(layout(24, [0, 12, 16])).unwrap();
    let narrow = translate(layout(12, [0, 0, 0])).unwrap_or_else(|e| panic!("{e}"));
    assert_ne!(wide, narrow, "the stride is part of the module");
    let asm = disassemble(&narrow).unwrap();
    assert!(asm.contains("  3\n") && asm.contains("OpIMul"), "a 12-byte stride steps three words per element:\n{asm}");
    spirv_val(&narrow);
}

#[test]
fn a_stride_that_is_not_a_whole_number_of_words_is_refused_not_misread() {
    match translate(layout(22, [0, 12, 16])) {
        Ok(spv) => panic!("a 22-byte stride translated ({} bytes)", spv.len()),
        Err(e) => assert!(e.contains("4-byte aligned"), "{e}"),
    }
}

#[test]
fn without_a_descriptor_the_old_layout_stays() {
    let spv = translate(KernelStageIn::default()).unwrap_or_else(|e| panic!("{e}"));
    let asm = disassemble(&spv).unwrap();
    assert!(asm.matches("OpTypeRuntimeArray").count() >= 4, "one array per member and the output as before:\n{asm}");
}

// The shape of a stage_in copy test over a packed float3 attribute (one attribute, no padding): the case that read 189 of
// 192 components wrong before the descriptor was honoured. The element step must follow the descriptor's stride, not the
// natural size of the attribute's type.
const ONE_FLOAT3: &str = include_str!("fixtures/gl/kernel_stage_in_one_float3.ll");

fn one_float3(stride: u32) -> Result<Vec<u8>, String> {
    let mut s = KernelStageIn::default();
    s.attributes[0] = Some(StageInAttribute { attribute: 0, buffer_index: 1, offset: 0, format: StageInFormat::Float3 });
    s.layouts[0] = Some(StageInLayout { buffer_index: 1, stride, step: StageInStep::GridX, rate: 1 });
    translate_native_no_retry_constructed_with_options(
        ONE_FLOAT3,
        Stage::Kernel,
        TransformOptions { kernel_stage_in: s, ..TransformOptions::default() },
    )
}

#[test]
fn one_float3_in_a_12_byte_stride_is_read_three_words_per_element_from_one_buffer() {
    let spv = one_float3(12).unwrap_or_else(|e| panic!("the layout must translate: {e}"));
    let asm = disassemble(&spv).expect("disassemble");
    // the kernel's output array plus one runtime array of words for the attribute buffer, and no unpack for a float attribute
    assert_eq!(asm.matches("OpTypeRuntimeArray").count(), 2, "{asm}");
    assert!(asm.contains("OpIMul") && asm.contains("  3\n"), "a 12-byte stride steps three words per element:\n{asm}");
    assert!(!asm.contains("UnpackUnorm4x8"), "{asm}");
    spirv_val(&spv);
}

#[test]
fn the_same_float3_in_a_16_byte_stride_steps_four_words_and_is_a_different_module() {
    let packed = one_float3(12).unwrap();
    let padded = one_float3(16).unwrap_or_else(|e| panic!("{e}"));
    assert_ne!(packed, padded, "the stride is part of the module");
    let asm = disassemble(&padded).unwrap();
    assert!(asm.contains("OpIMul") && asm.contains("  4\n"), "a 16-byte stride steps four words per element:\n{asm}");
    spirv_val(&padded);
}

fn one_half3(ll: &str, stride: u32) -> Result<Vec<u8>, String> {
    let mut s = KernelStageIn::default();
    s.attributes[0] = Some(StageInAttribute { attribute: 0, buffer_index: 1, offset: 0, format: StageInFormat::Half3 });
    s.layouts[0] = Some(StageInLayout { buffer_index: 1, stride, step: StageInStep::GridX, rate: 1 });
    translate_native_no_retry_constructed_with_options(
        ll,
        Stage::Kernel,
        TransformOptions { kernel_stage_in: s, ..TransformOptions::default() },
    )
}

#[test]
fn one_half3_in_an_8_byte_stride_unpacks_three_lanes_from_two_words() {
    let spv = one_half3(ONE_FLOAT3, 8).unwrap_or_else(|e| panic!("Half3 stride=8 must translate: {e}"));
    let asm = disassemble(&spv).expect("disassemble");
    assert_eq!(asm.matches("OpTypeRuntimeArray").count(), 2, "{asm}");
    assert!(asm.contains("OpIMul") && asm.contains("  2\n"), "an 8-byte stride steps two words per element:\n{asm}");
    assert_eq!(asm.matches("UnpackHalf2x16").count(), 2, "two 32-bit words unpacked for 6-byte Half3:\n{asm}");
    // Only 3 lanes are extracted from the two UnpackHalf2x16 pairs (plus 1 GlobalInvocationId.x + 3 stores).
    let unpack_ids: Vec<&str> = asm
        .lines()
        .filter(|l| l.contains("UnpackHalf2x16"))
        .filter_map(|l| l.split_whitespace().next())
        .collect();
    assert_eq!(unpack_ids.len(), 2, "{asm}");
    let extracted_from_unpack: usize = asm
        .lines()
        .filter(|l| l.contains("OpCompositeExtract") && unpack_ids.iter().any(|id| l.contains(id)))
        .count();
    assert_eq!(extracted_from_unpack, 3, "Half3 must drop the padding upper 16 bits of word 1:\n{asm}");
    spirv_val(&spv);
}

#[test]
fn one_half3_into_float4_fills_fourth_lane_with_one_not_padding() {
    // Modify the fixture so the [[stage_in]] parameter is float4 instead of float3.
    let float4_ll = ONE_FLOAT3
        .replace("<3 x float>", "<4 x float>")
        .replace("!\"float3\"", "!\"float4\"")
        .replace(
            "  ret void\n",
            "  %11 = getelementptr inbounds [3 x float], ptr addrspace(1) %1, i64 %4, i64 2\n  %12 = extractelement <4 x float> %0, i64 3\n  store float %12, ptr addrspace(1) %11, align 4\n  ret void\n",
        );
    let spv = one_half3(&float4_ll, 8).unwrap_or_else(|e| panic!("Half3->float4 stride=8 must translate: {e}"));
    let asm = disassemble(&spv).expect("disassemble");
    let unpack_ids: Vec<&str> = asm
        .lines()
        .filter(|l| l.contains("UnpackHalf2x16"))
        .filter_map(|l| l.split_whitespace().next())
        .collect();
    assert_eq!(unpack_ids.len(), 2, "{asm}");
    let extracted_from_unpack: usize = asm
        .lines()
        .filter(|l| l.contains("OpCompositeExtract") && unpack_ids.iter().any(|id| l.contains(id)))
        .count();
    assert_eq!(extracted_from_unpack, 3, "Half3->float4 must not extract lane 1 of word 1:\n{asm}");
    assert!(
        asm.lines().any(|l| l.contains("OpConstant") && l.trim_end().ends_with("  1")),
        "Half3->float4 must synthesize 1.0f for lane 3:\n{asm}"
    );
    spirv_val(&spv);
}

#[test]
fn one_half3_in_a_4_byte_stride_is_refused() {
    match one_half3(ONE_FLOAT3, 4) {
        Ok(spv) => panic!("a 4-byte stride for 6-byte Half3 translated ({} bytes)", spv.len()),
        Err(e) => assert!(e.contains("exceeds stride"), "{e}"),
    }
}
