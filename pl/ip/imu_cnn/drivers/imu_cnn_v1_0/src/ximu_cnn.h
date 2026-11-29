// ==============================================================
// Vitis HLS - High-Level Synthesis from C, C++ and OpenCL v2026.1 (64-bit)
// Tool Version Limit: 2026.06
// Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
// Copyright 2022-2026 Advanced Micro Devices, Inc. All Rights Reserved.
// 
// ==============================================================
#ifndef XIMU_CNN_H
#define XIMU_CNN_H

#ifdef __cplusplus
extern "C" {
#endif

/***************************** Include Files *********************************/
#ifndef __linux__
#include "xil_types.h"
#include "xil_assert.h"
#include "xstatus.h"
#include "xil_io.h"
#else
#include <stdint.h>
#include <assert.h>
#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <stddef.h>
#endif
#include "ximu_cnn_hw.h"

/**************************** Type Definitions ******************************/
#ifdef __linux__
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
#else
typedef struct {
#ifdef SDT
    char *Name;
#else
    u16 DeviceId;
#endif
    u64 Control_BaseAddress;
} XImu_cnn_Config;
#endif

typedef struct {
    u64 Control_BaseAddress;
    u32 IsReady;
} XImu_cnn;

typedef u32 word_type;

/***************** Macros (Inline Functions) Definitions *********************/
#ifndef __linux__
#define XImu_cnn_WriteReg(BaseAddress, RegOffset, Data) \
    Xil_Out32((BaseAddress) + (RegOffset), (u32)(Data))
#define XImu_cnn_ReadReg(BaseAddress, RegOffset) \
    Xil_In32((BaseAddress) + (RegOffset))
#else
#define XImu_cnn_WriteReg(BaseAddress, RegOffset, Data) \
    *(volatile u32*)((BaseAddress) + (RegOffset)) = (u32)(Data)
#define XImu_cnn_ReadReg(BaseAddress, RegOffset) \
    *(volatile u32*)((BaseAddress) + (RegOffset))

#define Xil_AssertVoid(expr)    assert(expr)
#define Xil_AssertNonvoid(expr) assert(expr)

#define XST_SUCCESS             0
#define XST_DEVICE_NOT_FOUND    2
#define XST_OPEN_DEVICE_FAILED  3
#define XIL_COMPONENT_IS_READY  1
#endif

/************************** Function Prototypes *****************************/
#ifndef __linux__
#ifdef SDT
int XImu_cnn_Initialize(XImu_cnn *InstancePtr, UINTPTR BaseAddress);
XImu_cnn_Config* XImu_cnn_LookupConfig(UINTPTR BaseAddress);
#else
int XImu_cnn_Initialize(XImu_cnn *InstancePtr, u16 DeviceId);
XImu_cnn_Config* XImu_cnn_LookupConfig(u16 DeviceId);
#endif
int XImu_cnn_CfgInitialize(XImu_cnn *InstancePtr, XImu_cnn_Config *ConfigPtr);
#else
int XImu_cnn_Initialize(XImu_cnn *InstancePtr, const char* InstanceName);
int XImu_cnn_Release(XImu_cnn *InstancePtr);
#endif

void XImu_cnn_Start(XImu_cnn *InstancePtr);
u32 XImu_cnn_IsDone(XImu_cnn *InstancePtr);
u32 XImu_cnn_IsIdle(XImu_cnn *InstancePtr);
u32 XImu_cnn_IsReady(XImu_cnn *InstancePtr);
void XImu_cnn_EnableAutoRestart(XImu_cnn *InstancePtr);
void XImu_cnn_DisableAutoRestart(XImu_cnn *InstancePtr);

void XImu_cnn_Set_input_r(XImu_cnn *InstancePtr, u64 Data);
u64 XImu_cnn_Get_input_r(XImu_cnn *InstancePtr);
u32 XImu_cnn_Get_pred_out(XImu_cnn *InstancePtr);
u32 XImu_cnn_Get_pred_out_vld(XImu_cnn *InstancePtr);
u32 XImu_cnn_Get_logits_out_BaseAddress(XImu_cnn *InstancePtr);
u32 XImu_cnn_Get_logits_out_HighAddress(XImu_cnn *InstancePtr);
u32 XImu_cnn_Get_logits_out_TotalBytes(XImu_cnn *InstancePtr);
u32 XImu_cnn_Get_logits_out_BitWidth(XImu_cnn *InstancePtr);
u32 XImu_cnn_Get_logits_out_Depth(XImu_cnn *InstancePtr);
u32 XImu_cnn_Write_logits_out_Words(XImu_cnn *InstancePtr, int offset, word_type *data, int length);
u32 XImu_cnn_Read_logits_out_Words(XImu_cnn *InstancePtr, int offset, word_type *data, int length);
u32 XImu_cnn_Write_logits_out_Bytes(XImu_cnn *InstancePtr, int offset, char *data, int length);
u32 XImu_cnn_Read_logits_out_Bytes(XImu_cnn *InstancePtr, int offset, char *data, int length);

void XImu_cnn_InterruptGlobalEnable(XImu_cnn *InstancePtr);
void XImu_cnn_InterruptGlobalDisable(XImu_cnn *InstancePtr);
void XImu_cnn_InterruptEnable(XImu_cnn *InstancePtr, u32 Mask);
void XImu_cnn_InterruptDisable(XImu_cnn *InstancePtr, u32 Mask);
void XImu_cnn_InterruptClear(XImu_cnn *InstancePtr, u32 Mask);
u32 XImu_cnn_InterruptGetEnabled(XImu_cnn *InstancePtr);
u32 XImu_cnn_InterruptGetStatus(XImu_cnn *InstancePtr);

#ifdef __cplusplus
}
#endif

#endif
