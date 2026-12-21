/* -------------------------------------------------------------------------
 * CSRGetDataAndIndices host side: op definition, InferShape/InferDataType and
 * tiling.
 *
 * DGL reference:
 *   include/dgl/aten/csr.h
 *   std::vector<runtime::NDArray> CSRGetDataAndIndices(
 *       CSRMatrix, NDArray rows, NDArray cols)
 *
 * Registered-op I/O (see README.md):
 *   required inputs : indptr, indices, rows, cols
 *   optional input  : data (when absent, the stored position is used)
 *   outputs         : out_rows / out_cols / out_data, shape [nnz]
 *                     out_count, shape [1] -> number of valid elements
 * The caller slices [0:out_count] to obtain the DGL result.
 * ------------------------------------------------------------------------- */
#include "../op_kernel/csr_get_data_and_indices_tiling.h"

#include <algorithm>
#include <cstdint>

#include "op_common/log/log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr size_t kInIndptr = 0;
constexpr size_t kInIndices = 1;
constexpr size_t kInRows = 2;
constexpr size_t kInCols = 3;
constexpr size_t kInData = 4;

constexpr uint32_t kIdTypeInt32 = 0;
constexpr uint32_t kIdTypeInt64 = 1;

// Workspace layout: one isolated 128B line per core for the match counters,
// followed by one int64 phase-1 result token per input pair.
constexpr uint64_t kCountStrideBytes = 128;
constexpr uint64_t kRecordTokenBytes = 8;

ge::graphStatus Get1DInputLen(gert::TilingContext* context, size_t index, const char* name, int64_t* len) {
    const gert::StorageShape* shape = context->GetInputShape(index);
    if (shape == nullptr) {
        OP_LOGE(context->GetNodeName(), "input %s is missing", name);
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& storageShape = shape->GetStorageShape();
    if (storageShape.GetDimNum() != 1) {
        OP_LOGE(context->GetNodeName(), "input %s must be 1-D, got rank %zu", name, storageShape.GetDimNum());
        return ge::GRAPH_FAILED;
    }
    *len = storageShape.GetDim(0);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetInputDtype(gert::TilingContext* context, size_t index, const char* name, ge::DataType* dtype) {
    const auto* desc = context->GetInputDesc(index);
    if (desc == nullptr) {
        OP_LOGE(context->GetNodeName(), "input %s desc is missing", name);
        return ge::GRAPH_FAILED;
    }
    *dtype = desc->GetDataType();
    return ge::GRAPH_SUCCESS;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    CSRGetDataAndIndicesTilingData* tiling = context->GetTilingData<CSRGetDataAndIndicesTilingData>();

    int64_t indptrLen = 0;
    int64_t nnz = 0;
    int64_t rowLen = 0;
    int64_t colLen = 0;
    if (Get1DInputLen(context, kInIndptr, "indptr", &indptrLen) != ge::GRAPH_SUCCESS ||
        Get1DInputLen(context, kInIndices, "indices", &nnz) != ge::GRAPH_SUCCESS ||
        Get1DInputLen(context, kInRows, "rows", &rowLen) != ge::GRAPH_SUCCESS ||
        Get1DInputLen(context, kInCols, "cols", &colLen) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (indptrLen < 1) {
        OP_LOGE(context->GetNodeName(), "indptr must contain at least one element");
        return ge::GRAPH_FAILED;
    }
    if (!(rowLen == colLen || rowLen == 1 || colLen == 1)) {
        OP_LOGE(context->GetNodeName(), "rows/cols length mismatch: %ld vs %ld", rowLen, colLen);
        return ge::GRAPH_FAILED;
    }

    ge::DataType idDtype = ge::DT_INT32;
    if (GetInputDtype(context, kInIndptr, "indptr", &idDtype) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (idDtype != ge::DT_INT32 && idDtype != ge::DT_INT64) {
        OP_LOGE(context->GetNodeName(), "indptr dtype must be int32/int64");
        return ge::GRAPH_FAILED;
    }
    const ge::DataType indexDtype = idDtype;
    const size_t idInputs[] = {kInIndptr, kInIndices, kInRows, kInCols};
    const char* idNames[] = {"indptr", "indices", "rows", "cols"};
    for (size_t k = 0; k < sizeof(idInputs) / sizeof(idInputs[0]); ++k) {
        ge::DataType dtype = ge::DT_INT32;
        if (GetInputDtype(context, idInputs[k], idNames[k], &dtype) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        if (dtype != indexDtype) {
            OP_LOGE(context->GetNodeName(), "input %s dtype does not match indices", idNames[k]);
            return ge::GRAPH_FAILED;
        }
    }

    const bool hasData = (context->GetOptionalInputTensor(kInData) != nullptr);
    if (hasData) {
        int64_t dataLen = 0;
        ge::DataType dataDtype = ge::DT_INT32;
        if (Get1DInputLen(context, kInData, "data", &dataLen) != ge::GRAPH_SUCCESS ||
            GetInputDtype(context, kInData, "data", &dataDtype) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        if (dataLen != nnz) {
            OP_LOGE(context->GetNodeName(), "data length %ld must equal nnz %ld", dataLen, nnz);
            return ge::GRAPH_FAILED;
        }
        if (dataDtype != indexDtype) {
            OP_LOGE(context->GetNodeName(), "data dtype must match indices");
            return ge::GRAPH_FAILED;
        }
    }

    tiling->numRows = indptrLen - 1;
    tiling->numCols = 0;
    tiling->nnz = nnz;
    tiling->rowLen = rowLen;
    tiling->colLen = colLen;
    tiling->outLen = std::max(rowLen, colLen);
    tiling->rowStride = (rowLen == 1 && colLen != 1) ? 0U : 1U;
    tiling->colStride = (colLen == 1 && rowLen != 1) ? 0U : 1U;
    tiling->hasData = hasData ? 1U : 0U;
    tiling->idType = (indexDtype == ge::DT_INT32) ? kIdTypeInt32 : kIdTypeInt64;

    uint32_t maxCoreNum = 1;
    size_t sysWorkspaceSize = 0;
    if (context->GetPlatformInfo() != nullptr) {
        platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
        maxCoreNum = platform.GetCoreNumAiv();
        sysWorkspaceSize = static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
    }
    if (maxCoreNum == 0) {
        maxCoreNum = 1;
    }
    const int64_t wantedCores = std::max<int64_t>(1, std::min<int64_t>(tiling->outLen, maxCoreNum));
    tiling->blockNum = static_cast<uint32_t>(wantedCores);
    tiling->reserved = 0;
    context->SetBlockDim(tiling->blockNum);
    if (tiling->blockNum > 1) {
        // Cross-core SyncAll requires all cores to be resident (batch schedule).
        context->SetScheduleMode(1);
    }

    size_t* workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        OP_LOGE(context->GetNodeName(), "workspace buffer is missing");
        return ge::GRAPH_FAILED;
    }
    workspace[0] = static_cast<size_t>(tiling->blockNum) * kCountStrideBytes +
                   static_cast<size_t>(tiling->outLen) * kRecordTokenBytes + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context) {
    const gert::Shape* indicesShape = context->GetInputShape(1);
    if (indicesShape == nullptr || indicesShape->GetDimNum() != 1) {
        return GRAPH_FAILED;
    }
    for (size_t out = 0; out < 3; ++out) {
        gert::Shape* outShape = context->GetOutputShape(out);
        *outShape = *indicesShape;
    }
    gert::Shape* countShape = context->GetOutputShape(3);
    countShape->SetDimNum(1);
    countShape->SetDim(0, 1);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
    const auto indicesDtype = context->GetInputDataType(1);
    context->SetOutputDataType(0, indicesDtype);
    context->SetOutputDataType(1, indicesDtype);
    context->SetOutputDataType(2, indicesDtype);
    context->SetOutputDataType(3, DT_INT64);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class CSRGetDataAndIndices : public OpDef {
public:
    explicit CSRGetDataAndIndices(const char* name) : OpDef(name) {
        this->Input("indptr")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("rows")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("cols")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("data")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out_rows")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out_cols")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out_data")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out_count")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
    }
};

OP_ADD(CSRGetDataAndIndices);
}  // namespace ops
