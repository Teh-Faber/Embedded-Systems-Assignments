// ==============================================================
// Vitis HLS - High-Level Synthesis from C, C++ and OpenCL v2026.1 (64-bit)
// Tool Version Limit: 2026.06
// Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
// Copyright 2022-2026 Advanced Micro Devices, Inc. All Rights Reserved.
// 
// ==============================================================
/***************************** Include Files *********************************/
#include "ximu_cnn.h"

/************************** Function Implementation *************************/
#ifndef __linux__
int XImu_cnn_CfgInitialize(XImu_cnn *InstancePtr, XImu_cnn_Config *ConfigPtr) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(ConfigPtr != NULL);

    InstancePtr->Control_BaseAddress = ConfigPtr->Control_BaseAddress;
    InstancePtr->IsReady = XIL_COMPONENT_IS_READY;

    return XST_SUCCESS;
}
#endif

void XImu_cnn_Start(XImu_cnn *InstancePtr) {
    u32 Data;

    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XImu_cnn_ReadReg(InstancePtr->Control_BaseAddress, XIMU_CNN_CONTROL_ADDR_AP_CTRL) & 0x80;
    XImu_cnn_WriteReg(InstancePtr->Control_BaseAddress, XIMU_CNN_CONTROL_ADDR_AP_CTRL, Data | 0x01);
}

u32 XImu_cnn_IsDone(XImu_cnn *InstancePtr) {
    u32 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XImu_cnn_ReadReg(InstancePtr->Control_BaseAddress, XIMU_CNN_CONTROL_ADDR_AP_CTRL);
    return (Data >> 1) & 0x1;
}

u32 XImu_cnn_IsIdle(XImu_cnn *InstancePtr) {
    u32 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XImu_cnn_ReadReg(InstancePtr->Control_BaseAddress, XIMU_CNN_CONTROL_ADDR_AP_CTRL);
    return (Data >> 2) & 0x1;
}

u32 XImu_cnn_IsReady(XImu_cnn *InstancePtr) {
    u32 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XImu_cnn_ReadReg(InstancePtr->Control_BaseAddress, XIMU_CNN_CONTROL_ADDR_AP_CTRL);
    // check ap_start to see if the pcore is ready for next input
    return !(Data & 0x1);
}

void XImu_cnn_EnableAutoRestart(XImu_cnn *InstancePtr) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XImu_cnn_WriteReg(InstancePtr->Control_BaseAddress, XIMU_CNN_CONTROL_ADDR_AP_CTRL, 0x80);
}

void XImu_cnn_DisableAutoRestart(XImu_cnn *InstancePtr) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XImu_cnn_WriteReg(InstancePtr->Control_BaseAddress, XIMU_CNN_CONTROL_ADDR_AP_CTRL, 0);
}

void XImu_cnn_Set_input_r(XImu_cnn *InstancePtr, u64 Data) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XImu_cnn_WriteReg(InstancePtr->Control_BaseAddress, XIMU_CNN_CONTROL_ADDR_INPUT_R_DATA, (u32)(Data));
    XImu_cnn_WriteReg(InstancePtr->Control_BaseAddress, XIMU_CNN_CONTROL_ADDR_INPUT_R_DATA + 4, (u32)(Data >> 32));
}

u64 XImu_cnn_Get_input_r(XImu_cnn *InstancePtr) {
    u64 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XImu_cnn_ReadReg(InstancePtr->Control_BaseAddress, XIMU_CNN_CONTROL_ADDR_INPUT_R_DATA);
    Data += (u64)XImu_cnn_ReadReg(InstancePtr->Control_BaseAddress, XIMU_CNN_CONTROL_ADDR_INPUT_R_DATA + 4) << 32;
    return Data;
}

u32 XImu_cnn_Get_pred_out(XImu_cnn *InstancePtr) {
    u32 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XImu_cnn_ReadReg(InstancePtr->Control_BaseAddress, XIMU_CNN_CONTROL_ADDR_PRED_OUT_DATA);
    return Data;
}

u32 XImu_cnn_Get_pred_out_vld(XImu_cnn *InstancePtr) {
    u32 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XImu_cnn_ReadReg(InstancePtr->Control_BaseAddress, XIMU_CNN_CONTROL_ADDR_PRED_OUT_CTRL);
    return Data & 0x1;
}

u32 XImu_cnn_Get_logits_out_BaseAddress(XImu_cnn *InstancePtr) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    return (InstancePtr->Control_BaseAddress + XIMU_CNN_CONTROL_ADDR_LOGITS_OUT_BASE);
}

u32 XImu_cnn_Get_logits_out_HighAddress(XImu_cnn *InstancePtr) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    return (InstancePtr->Control_BaseAddress + XIMU_CNN_CONTROL_ADDR_LOGITS_OUT_HIGH);
}

u32 XImu_cnn_Get_logits_out_TotalBytes(XImu_cnn *InstancePtr) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    return (XIMU_CNN_CONTROL_ADDR_LOGITS_OUT_HIGH - XIMU_CNN_CONTROL_ADDR_LOGITS_OUT_BASE + 1);
}

u32 XImu_cnn_Get_logits_out_BitWidth(XImu_cnn *InstancePtr) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    return XIMU_CNN_CONTROL_WIDTH_LOGITS_OUT;
}

u32 XImu_cnn_Get_logits_out_Depth(XImu_cnn *InstancePtr) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    return XIMU_CNN_CONTROL_DEPTH_LOGITS_OUT;
}

u32 XImu_cnn_Write_logits_out_Words(XImu_cnn *InstancePtr, int offset, word_type *data, int length) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr -> IsReady == XIL_COMPONENT_IS_READY);

    int i;

    if ((offset + length)*4 > (XIMU_CNN_CONTROL_ADDR_LOGITS_OUT_HIGH - XIMU_CNN_CONTROL_ADDR_LOGITS_OUT_BASE + 1))
        return 0;

    for (i = 0; i < length; i++) {
        *(int *)(InstancePtr->Control_BaseAddress + XIMU_CNN_CONTROL_ADDR_LOGITS_OUT_BASE + (offset + i)*4) = *(data + i);
    }
    return length;
}

u32 XImu_cnn_Read_logits_out_Words(XImu_cnn *InstancePtr, int offset, word_type *data, int length) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr -> IsReady == XIL_COMPONENT_IS_READY);

    int i;

    if ((offset + length)*4 > (XIMU_CNN_CONTROL_ADDR_LOGITS_OUT_HIGH - XIMU_CNN_CONTROL_ADDR_LOGITS_OUT_BASE + 1))
        return 0;

    for (i = 0; i < length; i++) {
        *(data + i) = *(int *)(InstancePtr->Control_BaseAddress + XIMU_CNN_CONTROL_ADDR_LOGITS_OUT_BASE + (offset + i)*4);
    }
    return length;
}

u32 XImu_cnn_Write_logits_out_Bytes(XImu_cnn *InstancePtr, int offset, char *data, int length) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr -> IsReady == XIL_COMPONENT_IS_READY);

    int i;

    if ((offset + length) > (XIMU_CNN_CONTROL_ADDR_LOGITS_OUT_HIGH - XIMU_CNN_CONTROL_ADDR_LOGITS_OUT_BASE + 1))
        return 0;

    for (i = 0; i < length; i++) {
        *(char *)(InstancePtr->Control_BaseAddress + XIMU_CNN_CONTROL_ADDR_LOGITS_OUT_BASE + offset + i) = *(data + i);
    }
    return length;
}

u32 XImu_cnn_Read_logits_out_Bytes(XImu_cnn *InstancePtr, int offset, char *data, int length) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr -> IsReady == XIL_COMPONENT_IS_READY);

    int i;

    if ((offset + length) > (XIMU_CNN_CONTROL_ADDR_LOGITS_OUT_HIGH - XIMU_CNN_CONTROL_ADDR_LOGITS_OUT_BASE + 1))
        return 0;

    for (i = 0; i < length; i++) {
        *(data + i) = *(char *)(InstancePtr->Control_BaseAddress + XIMU_CNN_CONTROL_ADDR_LOGITS_OUT_BASE + offset + i);
    }
    return length;
}

void XImu_cnn_InterruptGlobalEnable(XImu_cnn *InstancePtr) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XImu_cnn_WriteReg(InstancePtr->Control_BaseAddress, XIMU_CNN_CONTROL_ADDR_GIE, 1);
}

void XImu_cnn_InterruptGlobalDisable(XImu_cnn *InstancePtr) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XImu_cnn_WriteReg(InstancePtr->Control_BaseAddress, XIMU_CNN_CONTROL_ADDR_GIE, 0);
}

void XImu_cnn_InterruptEnable(XImu_cnn *InstancePtr, u32 Mask) {
    u32 Register;

    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Register =  XImu_cnn_ReadReg(InstancePtr->Control_BaseAddress, XIMU_CNN_CONTROL_ADDR_IER);
    XImu_cnn_WriteReg(InstancePtr->Control_BaseAddress, XIMU_CNN_CONTROL_ADDR_IER, Register | Mask);
}

void XImu_cnn_InterruptDisable(XImu_cnn *InstancePtr, u32 Mask) {
    u32 Register;

    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Register =  XImu_cnn_ReadReg(InstancePtr->Control_BaseAddress, XIMU_CNN_CONTROL_ADDR_IER);
    XImu_cnn_WriteReg(InstancePtr->Control_BaseAddress, XIMU_CNN_CONTROL_ADDR_IER, Register & (~Mask));
}

void XImu_cnn_InterruptClear(XImu_cnn *InstancePtr, u32 Mask) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XImu_cnn_WriteReg(InstancePtr->Control_BaseAddress, XIMU_CNN_CONTROL_ADDR_ISR, Mask);
}

u32 XImu_cnn_InterruptGetEnabled(XImu_cnn *InstancePtr) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    return XImu_cnn_ReadReg(InstancePtr->Control_BaseAddress, XIMU_CNN_CONTROL_ADDR_IER);
}

u32 XImu_cnn_InterruptGetStatus(XImu_cnn *InstancePtr) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    return XImu_cnn_ReadReg(InstancePtr->Control_BaseAddress, XIMU_CNN_CONTROL_ADDR_ISR);
}

