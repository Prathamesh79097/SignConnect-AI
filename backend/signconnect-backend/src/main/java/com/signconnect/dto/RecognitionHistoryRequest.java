
package com.signconnect.dto;

import java.math.BigDecimal;

import jakarta.validation.constraints.DecimalMax;
import jakarta.validation.constraints.DecimalMin;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Positive;
import jakarta.validation.constraints.Size;

public record RecognitionHistoryRequest(

        @Positive
        Long conversationId,

        @NotBlank
        String recognizedText,

        @Size(max = 30)
        String recognitionType,

        @DecimalMin("0.0")
        @DecimalMax("1.0")
        BigDecimal confidenceScore,

        @Size(max = 20)
        String detectedLanguage,

        @Size(max = 100)
        String modelName

) {
}
